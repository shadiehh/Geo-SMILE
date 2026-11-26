"""The Geo-SMILE method's constants, defined once.

Every default below is part of the Geo-SMILE method (Paper 1). The configuration
(:class:`~geosmile.core.config.GeoSMILEConfig`), the original API
(:mod:`geosmile.compat`) and the evaluation suite all read them from here.
"""

#: Perturbations per branch.
NUM_PERTURBATIONS = 4000
#: Seed of the perturbation draws and the surrogate split.
SEED = 42
#: Ridge penalty of the surrogate.
RIDGE_ALPHA = 1.0
#: Share of the perturbation pool used to fit candidate surrogates.
TRAIN_FRACTION = 0.6
#: Share used to choose the kernel; the remainder is the held-out split.
VALIDATION_FRACTION = 0.2
#: Share of geo players masked per coalition, (low, high).
GEO_SELECTION_FRACTION = (0.05, 0.10)
#: Minimum geo players masked per coalition, (low, high).
GEO_SELECTION_FLOOR = (5, 10)
#: Independent secondary Gaussian-jitter draws averaged per coalition (M).
SECONDARY_SAMPLES = 10
#: Jitter standard deviation, as a fraction of each column's own SD.
JITTER_SCALE = 0.1
#: Evaluation weights are clipped at this floor so a far perturbation cannot
#: drop out of a weighted metric.
MIN_WEIGHT = 1e-8
