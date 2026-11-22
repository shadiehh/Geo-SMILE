# FIGURE_REBUILD_CHECKLIST (old-estimand figures must be replaced; no manuscript edited)
| Item | Status |
|---|---|
| Method schematics (old Fig. 3 / Fig. 5: output-W1 response, K=50 draws) | MUST REPLACE: show masks -> secondary samples (M=10) -> expected prediction -> input marginal W1 -> kernel -> weighted ridge. PENDING |
| Chicago Geo coefficient map | DONE for 795 tracts, 100 and 160 groups (`figures/chicago_geo_coef_map_*`); keep-orientation sign. Use k=160 |
| Hull Geo map (168 LSOAs), Seattle Geo map (100 groups), Feature local maps (all cities) | PENDING: coefficients exist in `out/` (Hull, Chicago); Seattle after its run; script `scripts/geo_map.py` is the template |
| Consistency / intervention figures | PENDING: data in `tables/consistency_5seeds.csv`, `out/*_intervention.json` |
| Stability / accuracy / budget figures | EXCLUDED this pass (old-estimand figures remain invalid until recomputed) |
| GeoShapley comparison figures | FLAG for removal from Paper 1 (not recomputed, by instruction) |
