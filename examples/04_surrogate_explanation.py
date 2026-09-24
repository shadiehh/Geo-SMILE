"""The surrogate step on its own: kernel selection, refit, held-out fidelity.

Uses the XWhy-style surrogate factory (``LIME_RIDGE`` = weighted Ridge) and
Geo-SMILE's kernel-selecting trainer on a perturbation pool.

Run:  python examples/04_surrogate_explanation.py
"""

import numpy as np

from geosmile.distance import kept_fraction_distance
from geosmile.evaluation import surrogate_comparison
from geosmile.perturbation import mask_pool
from geosmile.surrogate import KernelSelectingTrainer, SurrogateFactory, SurrogateType

rng = np.random.default_rng(3)
players = ["crime_lag", "unemployment", "owner_occupied", "road_km", "noise"]
masks = mask_pool(2000, len(players), rng)  # 1 = player kept
true_effect = np.array([1.2, 0.6, -0.4, 0.2, 0.0])
# Masking a player shifts the prediction distribution by its |effect|.
responses = (1 - masks) @ np.abs(true_effect) + rng.normal(0, 0.02, len(masks))

trained = KernelSelectingTrainer.fit(
    x=masks,
    y=responses,
    distances=kept_fraction_distance(masks),
    player_names=players,
    seed=42,
    surrogate_type=SurrogateType.LIME_RIDGE,
)
fit = trained.fit
print(
    "Validation R2 by kernel:",
    {k: round(v, 3) for k, v in fit.validation_r2_by_kernel.items()},
)
print(f"Chosen: {fit.best_kernel}, bandwidth sigma = {fit.sigma:.3f}")
print(fit.importance.to_string(index=False))
print(trained.metrics)  # XWhy's fidelity container

# The same Ridge surrogate straight from the XWhy-style factory.
ridge = SurrogateFactory.create(
    method=SurrogateType.LIME_RIDGE, ridge_alpha=1.0, seed=42
)
ridge.fit(masks, responses)
print("Unweighted factory Ridge coefficients:", np.round(ridge.coefficients(), 3))

table = surrogate_comparison(
    masks,
    responses,
    kept_fraction_distance(masks),
    fit.best_kernel,
    fit.sigma,
    n_permutations=5,
)
print(table[["role", "surrogate", "weighted_r2"]].round(3).to_string(index=False))
