"""Extract every numeric claim from the Paper 1 source into claim_inventory.csv / PAPER1_CLAIM_AUDIT.csv.
Status is 'UNVERIFIED_OLD_ESTIMAND' for every number unless a rebuilt value exists (filled by later scripts)."""
import re, csv
from pathlib import Path
R = Path(r"D:\GEO SMILE CODE\paper1_smile_rebuild")
src = (R / "docs" / "main_inventory_source_364c849.tex").read_text(encoding="utf-8").splitlines()
sec, rows = "preamble", []
pat = re.compile(r"(?<![\w\\])[-+]?\d[\d,]*\.?\d*(?:e-?\d+)?%?")
for i, ln in enumerate(src, 1):
    m = re.search(r"\\(?:sub)*section\*?\{([^}]*)\}", ln)
    if m: sec = m.group(1)
    if ln.lstrip().startswith("%") or re.search(r"\\(usepackage|documentclass|includegraphics|label|cite)", ln) and not re.search(r"\d\.\d", ln):
        continue
    txt = re.sub(r"\\(cite[pt]?|ref|label|includegraphics)(\[[^\]]*\])?\{[^}]*\}", "", ln)
    for t in pat.findall(txt):
        t = t.strip(",")
        if re.fullmatch(r"\d{4}", t) and 1990 <= int(t) <= 2030: continue
        if not re.search(r"\.|%|\d{3,}", t) and len(t) < 2: continue
        rows.append({"line": i, "section": sec, "value": t, "context": ln.strip()[:160],
                     "estimand_dependent": "yes" if re.search(r"R\^?2|fidelity|stabil|consisten|Jaccard|Spearman|coeffic|AUROC|intervention|budget|sensitiv", ln, re.I) else "check",
                     "status": "UNVERIFIED_OLD_ESTIMAND", "rebuilt_value": "", "rebuilt_source": ""})
for name in ("claim_inventory.csv", "PAPER1_CLAIM_AUDIT.csv"):
    with open(R / name if name.startswith("PAPER") else R / "tables" / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "numeric claims")
