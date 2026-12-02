"""Emit the uncertainty table as LaTeX, straight from the computed CSV."""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results" / "cross_case_comparison" / "tables"
d = pd.read_csv(OUT / "uncertainty_intervals.csv")

ORDER = ["Location player, Pearson r", "Location player, fitted slope",
         "Location player, SD ratio", "Mean per-feature |r|",
         "GeoSensitivity vs |phi_GEO|, Pearson r"]
PRETTY = {
    "Location player, Pearson r": r"Location player, Pearson $r$",
    "Location player, fitted slope": r"\quad fitted slope",
    "Location player, SD ratio": r"\quad SD ratio $s_\beta/s_\phi$",
    "Mean per-feature |r|": r"Mean per-feature $|r|$",
    "GeoSensitivity vs |phi_GEO|, Pearson r":
        r"GeoSensitivity vs.\ $|\phi_{\mathrm{GEO}}|$, $r$",
}

lines = []
for stat in ORDER:
    row = [PRETTY[stat]]
    for city in ("hull", "seattle", "chicago"):
        m = d[(d.city == city) & (d.statistic == stat)]
        if m.empty:
            row.append("--")
            continue
        r = m.iloc[0]
        row.append(f"{r.estimate:.3f} [{r.block_lo:.3f}, {r.block_hi:.3f}]")
    lines.append(" & ".join(row) + r" \\")

widths = d.groupby("city")["width_ratio"].median()
print("\n".join(lines))
print()
print("median block/iid interval width ratio:")
for c in ("hull", "seattle", "chicago"):
    print(f"  {c}: {widths[c]:.1f}x")
