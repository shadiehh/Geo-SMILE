# PAPER1_METHOD_TRANSITION (what the manuscript must say once these numbers replace the old ones)
1. Dependent variable: expected black-box prediction (mean over M=10 secondary samples and all explained rows), NOT the output Wasserstein-1. W1 is the *input* locality distance (sum of marginal ECDF areas), kernel exp(-D^2/sigma^2), sigma = median training distance.
2. K=50 and the "per-player output-W1 response" are removed; N=4000, M=10.
3. Feature branch: predictors only, coordinates untouched; Geo branch: random-donor relocation, one coefficient per spatial player (Chicago: 160 KMeans groups of tracts; Hull: 168 LSOAs; Seattle: 100 groups). Chicago's earlier 795-tract design gives held-out R2 0.70 and is reported as a coverage limitation.
4. Sign: Geo coefficients are reported as the effect of KEEPING the location (minus the relocation coefficient), as in Paper 2.
5. Fidelity is held-out by distinct mask (group split) with train-only sigma; Chicago Geo 0.83, Hull 0.89, Feature 0.94 / 0.91 (5-seed means).
6. Coefficient scale: Geo coefficients scale with group size over n (fixed-support mean); do not compare across designs/cities by magnitude.
7. Intervention: signed hypothesis holds in all four city-branch cells; the magnitude hypothesis fails for Chicago Feature (opposite-sign top predictors cancel).
8. Explained population includes training rows of the black box (Chicago all-row R2 0.90 vs held-out 0.79): predictive metrics must be quoted on the held-out split.
