# Hull

Run order (needs Hull's full 30-predictor panel and a trained black-box model; not vendored --
see the root README's "Verified vs. not verified"):

```
py -3.13 select_players_xgb.py                                      # gain_top9
py -3.13 select_players_variant.py                                   # spatial_gain9 (adopted)
py -3.13 ../../tests/test_fast_equivalence.py                        # must pass before any number
py -3.13 run_comparison_arm.py --player-set spatial_gain9 --rows all
py -3.13 hull_coord_included_smile_aligned.py 42
py -3.13 eval_hull_10player_trio.py
py -3.13 hull_methodology_arm.py
py -3.13 hull_interaction_terms.py
py -3.13 hull_gwr_benchmark.py                                        # independent GWR cross-check
```

`reference_data/` holds Hull's official LSOA boundaries, the LSOA-month panel (centroids/
covariates only), the expert feature ranking, and the adopted player set's selection record --
the small, fixed reference inputs several of the above scripts and `../../visualisation/*.py`
read. Hull's already-computed results are vendored at `../../results/hull/`.

`run_comparison_arm.py` and `hull_methodology_arm.py` reuse the canonical, FIXED sign-convention
copy of `geosmile_hull_twobranch.py` from the root repository's `case_studies/hull/core/` --
see the root README for why this matters and how it was verified.
