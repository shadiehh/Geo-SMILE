#!/bin/bash
# re-launch until the N=10000 Seattle Geo budget run produces its results file (resumes from checkpoint after a crash)
cd "D:/GEO SMILE CODE/Geo-SMILE/chicago_seattle"
for i in 1 2 3 4 5 6; do
  [ -f "D:/GEO SMILE CODE/paper1_smile_rebuild/out/seattle_N10000_s42_geo_results.json" ] && break
  NBUDGET=10000 py -3.13 "D:/GEO SMILE CODE/paper1_smile_rebuild/scripts/core_run.py" seattle 42 geo >> "D:/GEO SMILE CODE/paper1_smile_rebuild/logs/budget_seattle_geo2.log" 2>&1
done
