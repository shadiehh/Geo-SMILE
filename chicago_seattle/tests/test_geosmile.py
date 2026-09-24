"""Regression tests for the shared GeoSMILE core and evaluation suite.

Deliberately NOT frozen-number tests: the refactor changes the numbers by design, so
asserting published values would lock in results we are trying to regenerate. Instead
these assert properties that must hold for any correct implementation -- recovered
ordering against a known ground truth, invariants, and configuration locks.

Run from this folder:  py -3.13 -m pytest tests/ -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import city_data  # noqa: E402
import geosmile as gs  # noqa: E402
import geosmile_eval as ev  # noqa: E402
import geosmile_stability as stab  # noqa: E402


class LinearStub:
    """Predicts a known linear combination, so the true ranking is analytic."""

    def __init__(self, weights: dict[str, float]):
        self.weights = weights

    def fit(self, X, y):  # noqa: D102 - present only to satisfy the estimator contract
        return self

    def predict(self, X):
        X = pd.DataFrame(X)
        return sum(w * X[c].to_numpy(dtype=float) for c, w in self.weights.items())


# Eight feature players, matching the real branches (Seattle Feature-A has 8, Chicago 9).
# Three carry signal, five are inert -- so "signal outranks noise" is a meaningful claim.
PLAYERS = ["big", "mid", "small", "n1", "n2", "n3", "n4", "n5"]
SIGNAL = {"big": 10.0, "mid": 4.0, "small": 2.0}
WEIGHTS = {**{p: 0.0 for p in PLAYERS}, **SIGNAL, "easting": 0.0, "northing": 0.0}


@pytest.fixture
def toy() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    n, n_zones = 240, 12
    zone = rng.integers(0, n_zones, n)
    frame = pd.DataFrame({
        "zone_id": zone,
        "easting": rng.uniform(0, 100, n_zones)[zone],
        "northing": rng.uniform(0, 100, n_zones)[zone],
        **{p: rng.normal(size=n) for p in PLAYERS},
    })
    return frame, np.zeros(n)


def build(frame, y, **kw) -> gs.GeoSMILE:
    return gs.GeoSMILE(
        X=frame, y=y,
        feature_columns=PLAYERS,
        spatial_columns=["easting", "northing"],
        spatial_unit_id="zone_id",
        model=LinearStub(WEIGHTS),
        seed=42,
        **kw,
    )


# --- mask pool -----------------------------------------------------------

def test_mask_pool_covers_both_extremes_and_is_unique():
    masks = gs.mask_pool(500, 5, np.random.default_rng(0))
    assert masks.shape[1] == 5
    assert (masks.max(axis=1) == 1).any() and (masks.min(axis=1) == 0).any()
    assert any((row == 1).all() for row in masks), "all-kept mask must be present"
    assert any((row == 0).all() for row in masks), "all-masked mask must be present"
    assert len(np.unique(masks, axis=0)) == len(masks), "pool must be deduplicated"


def test_mask_pool_saturates_at_the_full_design_space():
    # With few players the pool is an exhaustive enumeration, not a sample: 2**n.
    assert len(gs.mask_pool(10_000, 4, np.random.default_rng(0))) == 2 ** 4


# --- core algorithm ------------------------------------------------------

def test_feature_branch_recovers_known_ranking(toy):
    explainer = build(*toy)
    result = explainer.explain_feature_branch(n_perturb=400)
    ranked = result.importance["player"].tolist()
    assert ranked[0] == "big", f"dominant player should rank first, got {ranked}"
    assert set(ranked[: len(SIGNAL)]) == set(SIGNAL), (
        f"the signal-carrying players should outrank every inert one, got {ranked}"
    )
    assert (result.importance["abs_coefficient"] >= 0).all()
    assert len(result.importance) == len(PLAYERS)


def test_feature_branch_retains_perturbed_predictions(toy):
    frame, y = toy
    result = build(frame, y).explain_feature_branch(n_perturb=400)
    assert result.all_pert is not None
    assert result.all_pert.shape == (len(result.surrogate.masks), len(frame))
    assert result.all_pert.dtype == np.float32


def test_geo_distance_grows_with_masking(toy):
    """Regression test: the geo branch marks masked units with 1, so its distance
    must increase as more units are masked. Reusing the feature convention here
    silently inverts the kernel weighting."""
    result = build(*toy).explain_geo_branch(n_perturb=200)
    masked_fraction = result.surrogate.masks.mean(axis=1)
    distances = result.surrogate.distances
    assert np.corrcoef(masked_fraction, distances)[0, 1] > 0.99


def test_importance_tie_break_is_deterministic():
    fit = gs.SurrogateFit(
        coefficients=np.array([0.5, -0.5, 0.5]),
        player_names=["c", "a", "b"],
        best_kernel="rbf", sigma=0.5, validation_r2_by_kernel={}, fidelity={},
        masks=np.zeros((2, 3)), responses=np.zeros(2), distances=np.zeros(2),
    )
    assert fit.importance["player"].tolist() == ["a", "b", "c"]


def test_local_effects_shape_and_alignment(toy):
    frame, y = toy
    explainer = build(frame, y)
    result = explainer.explain_feature_branch(n_perturb=400)
    effects, r2 = explainer.local_effects(result)
    assert effects.shape == (len(frame), len(PLAYERS))
    assert list(effects.columns) == PLAYERS
    assert effects.index.equals(frame.index) and r2.index.equals(frame.index)
    # The dominant player should carry the largest mean local effect.
    assert effects.abs().mean().idxmax() == "big"


def test_local_effects_carry_the_contribution_sign(toy):
    """For f = sum w_p x_p, player p's true local contribution is w_p (x_p - baseline_p).
    The local coefficient must recover that with the right SIGN: positive where the
    unit's own value raises the prediction above the baseline."""
    frame, y = toy
    explainer = build(frame, y)
    effects, _ = explainer.local_effects(explainer.explain_feature_branch(n_perturb=4000))
    for player, weight in SIGNAL.items():
        truth = weight * (frame[player] - explainer.baseline[player])
        assert np.corrcoef(effects[player], truth)[0, 1] > 0.99, f"{player}: sign or shape wrong"
        slope = np.polyfit(truth, effects[player], 1)[0]
        assert 0.8 < slope < 1.1, f"{player}: slope {slope:.3f} should be ~1 (mild Ridge shrinkage)"


def test_player_groups_mask_coordinates_as_one_location_player(toy):
    """Feature-B: both coordinate columns masked together as a single 'location' player."""
    frame, y = toy
    groups = {**{p: [p] for p in PLAYERS}, "location": ["easting", "northing"]}
    explainer = gs.GeoSMILE(
        X=frame, y=y, feature_columns=PLAYERS, spatial_columns=["easting", "northing"],
        model=LinearStub({**WEIGHTS, "easting": 0.2}), player_groups=groups, seed=42,
    )
    result = explainer.explain_feature_branch(n_perturb=4000)
    ranked = result.importance["player"].tolist()
    assert len(ranked) == len(PLAYERS) + 1 and "location" in ranked
    inert = [p for p in PLAYERS if p not in SIGNAL]
    assert ranked.index("location") < min(ranked.index(p) for p in inert), ranked
    effects, _ = explainer.local_effects(result)
    truth = 0.2 * (frame["easting"] - explainer.baseline["easting"])
    assert np.corrcoef(effects["location"], truth)[0, 1] > 0.99


def test_player_groups_reject_columns_outside_the_model(toy):
    frame, y = toy
    with pytest.raises(ValueError, match="player_groups"):
        gs.GeoSMILE(X=frame, y=y, feature_columns=PLAYERS, spatial_columns=["easting", "northing"],
                    model=LinearStub(WEIGHTS), player_groups={"ghost": ["not_a_column"]})


def test_local_effects_rejects_geo_result(toy):
    explainer = build(*toy)
    geo = explainer.explain_geo_branch(n_perturb=100)
    with pytest.raises(ValueError, match="all_pert"):
        explainer.local_effects(geo)


def test_fidelity_metrics_are_finite(toy):
    result = build(*toy).explain_feature_branch(n_perturb=400)
    for key in ("R2", "MAE", "RMSE"):
        assert np.isfinite(result.fidelity[key]), f"{key} must be finite"


# --- evaluation suite ----------------------------------------------------

def test_sparsity_bounds_and_degenerate_input():
    concentrated = ev.sparsity_entropy_metrics([10.0, 0.0, 0.0, 0.0])
    spread = ev.sparsity_entropy_metrics([1.0, 1.0, 1.0, 1.0])
    assert concentrated["hoyer"] > spread["hoyer"]
    assert concentrated["entropy"] < spread["entropy"]
    assert concentrated["nonzero"] == 1 and spread["nonzero"] == 4


def test_consistency_of_identical_runs_is_perfect():
    run = np.array([3.0, 1.0, 2.0, 0.5])
    out = ev.consistency_metrics(np.vstack([run, run, run]))
    assert out["Rank Spearman Mean"] == pytest.approx(1.0)
    assert out["Top-20% Jaccard Mean"] == pytest.approx(1.0)


def test_surrogate_comparison_covers_the_reported_table(toy):
    result = build(*toy).explain_feature_branch(n_perturb=400)
    s = result.surrogate
    table = ev.surrogate_comparison(
        s.masks, s.responses, s.distances, s.best_kernel, s.sigma, seed=42, n_permutations=3
    )
    assert set(table["role"]) == {"candidate", "control", "baseline"}
    assert "Weighted Ridge" in set(table["surrogate"])
    assert {"Tweedie GLM", "Poisson GLM", "Kernel ridge (RBF)"} <= set(table["surrogate"])
    assert table[["r2", "mae", "rmse"]].notna().all().all()


def test_surrogate_roles_survive_a_csv_round_trip(toy, tmp_path):
    """pandas reads the string "null" back as NaN, which silently erased the role."""
    s = build(*toy).explain_feature_branch(n_perturb=400).surrogate
    table = ev.surrogate_comparison(
        s.masks, s.responses, s.distances, s.best_kernel, s.sigma, seed=42, n_permutations=2
    )
    table.to_csv(tmp_path / "t.csv", index=False)
    assert pd.read_csv(tmp_path / "t.csv")["role"].notna().all()


@pytest.mark.parametrize("surrogate", ["Elastic net (weak)", "Tweedie GLM", "Poisson GLM", "Weighted Ridge"])
def test_surrogate_fidelity_is_invariant_to_response_scale(toy, surrogate):
    """W1 responses differ in scale between cities (Seattle's are ~20x smaller). A
    surrogate whose penalty depends on that scale would report the scale, not the family.
    R2 is scale-free, so it must not move when every response is shrunk 1000x."""
    s = build(*toy).explain_feature_branch(n_perturb=400).surrogate

    def r2_at(scale: float) -> float:
        table = ev.surrogate_comparison(
            s.masks, s.responses * scale, s.distances, s.best_kernel, s.sigma,
            seed=42, n_permutations=1,
        )
        return float(table.loc[table["surrogate"] == surrogate, "r2"].iloc[0])

    assert r2_at(1e-3) == pytest.approx(r2_at(1.0), abs=0.02)


def test_distance_ablation_scores_every_pair(toy):
    result = build(*toy).explain_feature_branch(n_perturb=400)
    s = result.surrogate
    tr, va, _ = gs.split_masks(len(s.masks), 42)
    variants = {"euclidean": s.distances ** 0.5, "squared": s.distances ** 2}
    table = ev.distance_ablation_table(s.masks, s.responses, variants, tr, va)
    assert len(table) == len(variants) * len(gs.KERNELS)
    assert table["val_R2"].notna().all()


def _brute_cosine(Z_orig: np.ndarray, Z_pert: np.ndarray) -> float:
    a, b = Z_orig.ravel(), Z_pert.ravel()
    return 1.0 - float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_feature_distance_variants_match_brute_force(toy):
    frame, y = toy
    groups = {**{p: [p] for p in PLAYERS}, "location": ["easting", "northing"]}
    exp = gs.GeoSMILE(X=frame, y=y, feature_columns=PLAYERS, spatial_columns=["easting", "northing"],
                      model=LinearStub(WEIGHTS), player_groups=groups, seed=42)
    masks = gs.mask_pool(40, len(exp.players), np.random.default_rng(3))
    got = ev.feature_distance_variants(exp, masks)
    assert set(got) == {"euclidean", "cosine", "wasserstein"}, "no cardinality-based distances"

    cols = exp.all_columns
    X = frame[cols].to_numpy(float)
    base = exp.baseline[cols].to_numpy(float)
    mean, sd = X.mean(0), X.std(0) + 1e-12
    for r, mask in enumerate(masks):
        P = X.copy()
        masked_cols = [cols.index(c) for j in np.flatnonzero(mask == 0) for c in groups[exp.players[j]]]
        P[:, masked_cols] = base[masked_cols]
        D = (P - X) / sd
        assert got["euclidean"][r] == pytest.approx(np.sqrt((D ** 2).mean(0).sum()), rel=1e-9, abs=1e-12)
        assert got["cosine"][r] == pytest.approx(_brute_cosine((X - mean) / sd, (P - mean) / sd), abs=1e-9)


def test_geo_distance_variants_match_brute_force(toy):
    frame, y = toy
    exp = build(frame, y)
    geo = exp.explain_geo_branch(n_perturb=30)
    masks = geo.surrogate.masks
    got = ev.geo_distance_variants(exp, masks)
    assert set(got) == {"coord_displacement", "cosine"}, "no cardinality-based distances"

    players, row_to_player = exp._geo_players()
    coords = frame[["easting", "northing"]].to_numpy(float)
    base = exp.baseline[["easting", "northing"]].to_numpy(float)
    mean, sd = coords.mean(0), coords.std(0) + 1e-12
    for r, mask in enumerate(masks):
        rows = np.isin(row_to_player, np.flatnonzero(mask == 1))
        P = coords.copy()
        P[rows] = base
        assert got["coord_displacement"][r] == pytest.approx(np.linalg.norm(coords[rows] - base, axis=1).mean())
        assert got["cosine"][r] == pytest.approx(_brute_cosine((coords - mean) / sd, (P - mean) / sd), abs=1e-9)


def test_kmeans_groups_are_padded_labels_of_the_requested_count(toy):
    frame, _ = toy
    labels = ev.kmeans_spatial_groups(frame, ["easting", "northing"], n_groups=6, seed=42)
    assert len(labels) == len(frame)
    assert len(set(labels)) <= 6 and all(label.startswith("g") for label in labels)


# --- ATT stability (boundary hold-out) ------------------------------------

def test_boundary_cluster_is_the_edge_unit_and_its_nearest_neighbours():
    rng = np.random.default_rng(1)
    coords = rng.uniform(0, 100, size=(200, 2))
    for direction, (axis, sign) in stab.DIRECTIONS.items():
        held = stab.boundary_cluster(coords, direction, size=10)
        assert len(held) == 10 and len(set(held)) == 10
        extreme = int(np.argmax(sign * coords[:, axis]))
        assert extreme in held, f"{direction}: the edge-most unit must be held out"
        d = np.linalg.norm(coords - coords[extreme], axis=1)
        outside = np.setdiff1d(np.arange(len(coords)), held)
        assert d[held].max() <= d[outside].min(), f"{direction}: cluster must be the nearest units"


def test_figure_style_does_not_shadow_the_core_module():
    """figure_style adds the parent folder to sys.path for viz_style; a stray geosmile.py
    there must not replace the core. The core is now the installed `geosmile` package
    (src/geosmile), and geosmile_eval is this folder's re-export of its evaluation suite."""
    import figure_style  # noqa: F401  (import for its side effect on sys.path)
    import importlib

    core = importlib.import_module("geosmile")
    assert Path(core.__file__).name == "__init__.py" and Path(core.__file__).parent.name == "geosmile"
    assert hasattr(core, "GeoSMILEExplainer") and hasattr(core, "GeoSMILE")
    assert Path(importlib.import_module("geosmile_eval").__file__).parent == ROOT


def test_unimportant_anchor_scores_the_cluster_not_the_anchor():
    """The anchor rule must rank candidates by the cluster they pull in.

    Scoring the anchor alone silently picked Seattle's *most* important boundary cluster:
    a sale scoring 0.0023 that dragged in 166 neighbours averaging 0.0389. The decoy below
    reproduces that shape -- a near-zero anchor surrounded by high-importance neighbours.
    """
    # A line of units along the northing axis; the two northernmost blocks are candidates.
    coords = np.column_stack([np.zeros(40), np.arange(40, dtype=float)])
    coords[:, 0] = np.tile([0.0, 0.1], 20)          # pairs, so a size-4 cluster is local
    importance = np.full(40, 0.02)
    importance[38:40] = 0.0001                       # the honest cluster: quiet throughout
    importance[36:38] = 0.02
    importance[34] = 0.00001                         # decoy anchor: near zero ...
    importance[30:34] = 0.9                          # ... but its neighbours are huge

    anchor_only = stab.choose_anchor(coords, "north", importance=importance, size=1, frac=0.5)
    clustered = stab.choose_anchor(coords, "north", importance=importance, size=4, frac=0.5)

    assert anchor_only == 34, "size=1 still scores the single unit, as Chicago's tracts do"
    decoy = stab.boundary_cluster(coords, "north", 4, anchor=34)
    chosen = stab.boundary_cluster(coords, "north", 4, anchor=clustered)
    assert np.abs(importance[chosen]).mean() < np.abs(importance[decoy]).mean(), (
        "cluster scoring must reject an anchor whose neighbours are important"
    )
    # And the edge rule stays exactly Hull's: the outermost unit, whatever it scores.
    assert stab.choose_anchor(coords, "north") == int(np.argmax(coords[:, 1]))


def test_boundary_holdout_stability_end_to_end(toy):
    frame, y = toy
    data = city_data.CityData(
        city="toy", X=frame[PLAYERS + ["easting", "northing"]], y=pd.Series(y),
        players=PLAYERS, spatial_columns=["easting", "northing"], target="y",
        unit_id=pd.Series(np.arange(len(frame)).astype(str)),
    )
    row, units, rankings = stab.run_direction(
        data, "north", n_groups=12, feature_k=3, geo_k=5, n_perturb=150, seed=42,
        fit=lambda X, y: LinearStub(WEIGHTS),
    )
    assert row["n_heldout"] == round(len(frame) / 12)
    assert row["n_retained"] + row["n_heldout"] == len(frame)
    assert row["geo_n_players"] <= 12 + 1, "the held-out cluster is exactly one extra player"
    assert 1 <= row["geo_added_rank"] <= row["geo_n_players"]
    for key in ("feature_jaccard_top3", "geo_jaccard_top5"):
        assert 0.0 <= row[key] <= 1.0
    # Same model, same retained rows: the prediction control must be exactly 1.
    assert row["prediction_spearman_control"] == pytest.approx(1.0)
    # An inert-coordinate stub cannot change the feature ranking by adding reference rows.
    assert row["feature_jaccard_top3"] == pytest.approx(1.0)
    assert len(units) == row["n_heldout"] and units["is_anchor"].sum() == 1
    assert set(rankings["run"]) == {"baseline", "modified"} and set(rankings["branch"]) == {"feature", "geo"}


# --- configuration locks -------------------------------------------------

def test_published_configuration_is_unchanged():
    assert gs.RIDGE_ALPHA == 1.0
    assert gs.N_PERTURB_DEFAULT == 4000
    assert (gs.TRAIN_FRAC, gs.VAL_FRAC) == (0.6, 0.2)
    assert gs.RANDOM_SEED_DEFAULT == 42
    assert gs.KERNELS == ("rbf", "laplace", "inverse")


def test_split_is_seeded_and_proportioned():
    tr, va, te = gs.split_masks(1000, 42)
    assert (len(tr), len(va), len(te)) == (600, 200, 200)
    assert len(set(tr) | set(va) | set(te)) == 1000, "splits must partition the pool"
    assert gs.split_masks(1000, 42)[0].tolist() == tr.tolist(), "same seed, same split"


# --- full pipeline smoke test ---------------------------------------------

def test_pipeline_runs_end_to_end_and_writes_map_ready_tables(toy, tmp_path):
    import geosmile_pipeline as pipe

    frame, y = toy
    data = city_data.CityData(
        city="toy", X=frame[PLAYERS + ["easting", "northing"]], y=pd.Series(frame["big"] * 10.0),
        players=PLAYERS, spatial_columns=["easting", "northing"], target="y",
        unit_id=pd.Series(np.arange(len(frame)).astype(str)),
    )
    pipe.run_data(data, tmp_path, n_perturb=200, n_groups=12, skip_geoshapley=True,
                  fit=lambda X, y: LinearStub({**WEIGHTS, "easting": 0.2}))

    for branch in ("feature_a", "feature_b", "geo"):
        for name in ("global_importance", "kernel_selection", "metrics", "convergence",
                     "surrogate_comparison", "distance_ablation", "consistency_per_player"):
            assert (tmp_path / branch / f"{name}.csv").exists(), f"{branch}/{name}.csv missing"
    units = pd.read_csv(tmp_path / "units_explanations.csv")
    assert len(units) == len(frame)
    assert {"geo_sensitivity", "feature_b__location", "cosal_signed__big", "dominant_player"} <= set(units.columns)
    assert units["dominant_player"].mode()[0] == "big"
    summary = pd.read_csv(tmp_path / "summary.csv")
    assert {"Feature-A", "Feature-B", "Geo"} <= set(summary["Branch"])
    assert not summary["Category"].str.contains("Accuracy").any(), "no ground truth: accuracy must not be reported"
    assert not summary["Category"].str.contains("Monotonicity").any(), "no cardinality checks by design"


def test_pipeline_resume_reproduces_a_fresh_run(toy, tmp_path):
    """An interrupted run must continue from finished branches and give identical output."""
    import shutil

    import geosmile_pipeline as pipe

    frame, _ = toy
    data = city_data.CityData(
        city="toy", X=frame[PLAYERS + ["easting", "northing"]], y=pd.Series(frame["big"] * 10.0),
        players=PLAYERS, spatial_columns=["easting", "northing"], target="y",
        unit_id=pd.Series(np.arange(len(frame)).astype(str)),
    )
    kw = dict(n_perturb=200, n_groups=12, skip_geoshapley=True, fit=lambda X, y: LinearStub(WEIGHTS))
    fresh, resumed = tmp_path / "fresh", tmp_path / "resumed"
    pipe.run_data(data, fresh, **kw)

    # Simulate an interruption inside Feature-B: Feature-A finished, Feature-B half-written.
    shutil.copytree(fresh / "feature_a", resumed / "feature_a")
    (resumed / "feature_b").mkdir(parents=True)
    shutil.copy(fresh / "feature_b" / "global_importance.csv", resumed / "feature_b")
    pipe.run_data(data, resumed, **kw)

    for name in ("units_explanations.csv", "summary.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(fresh / name), pd.read_csv(resumed / name))
    steps = pd.read_csv(resumed / "pipeline_timings.csv")["step"]
    assert not steps.str.startswith("Feature-A").any(), "finished branch must be reloaded, not recomputed"
    assert steps.str.startswith("Feature-B").any(), "half-written branch must be recomputed"


# --- branch importance scores ---------------------------------------------

def test_geo_branch_ranks_by_signed_coefficient_feature_branch_by_magnitude(toy):
    """The geo response is intensive (W1 over masked rows only), so a large negative
    coefficient marks a group that DILUTES the shift, not an important one. Geo must rank
    by the signed coefficient; the feature branch keeps ranking by magnitude."""
    frame, y = toy
    explainer = build(frame, y)
    geo = explainer.explain_geo_branch(n_perturb=200).importance
    assert (geo["score"] == geo["coefficient"]).all()
    assert geo["score"].is_monotonic_decreasing
    feat = explainer.explain_feature_branch(n_perturb=400).importance
    assert (feat["score"] == feat["abs_coefficient"]).all()
    assert feat["score"].is_monotonic_decreasing


def test_geo_faithfulness_uses_signed_ranking(toy):
    """Top-k by signed coefficient must shift predictions at least as much as bottom-k,
    which is exactly what failed (p = 0.94) when Seattle's geo branch ranked by |coef|."""
    frame, y = toy
    stub = LinearStub({**WEIGHTS, "easting": 0.3, "northing": -0.2})
    explainer = gs.GeoSMILE(X=frame, y=y, feature_columns=PLAYERS, spatial_columns=["easting", "northing"],
                            spatial_unit_id="zone_id", model=stub, seed=42)
    result = explainer.explain_geo_branch(n_perturb=600)
    faith = explainer.faithfulness(result, k=3, n_random=100)
    assert faith["top_response"] >= faith["bottom_response"]


def test_consistency_returns_raw_runs(toy):
    frame, y = toy
    out = build(frame, y).consistency("geo", seeds=[1, 2, 3], n_perturb=100)
    assert list(out["runs"]["seed"]) == [1, 2, 3]
    assert out["runs"].shape[1] == 12 + 1  # one column per geo player, plus the seed


def test_geoshapley_chunking_gives_identical_values():
    """The pipeline explains all units in chunks; that is only valid if tree-path GeoShapley
    is computed row by row, so chunked and single-pass results must match exactly."""
    geoshapley = pytest.importorskip("geoshapley")
    from xgboost import XGBRegressor

    import geosmile_pipeline as pipe

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=120), "b": rng.normal(size=120),
                      "x": rng.uniform(0, 10, 120), "y": rng.uniform(0, 10, 120)})
    target = 2 * X["a"] - X["b"] + 0.3 * X["x"] * X["y"] + rng.normal(0, 0.1, 120)
    model = XGBRegressor(n_estimators=30, max_depth=3, random_state=0).fit(X, target)
    explainer = geoshapley.GeoShapleyTreeExplainer(model, g=2)
    ids = np.arange(40).astype(str)

    whole = pipe._geoshapley_frame(explainer.explain(X.iloc[:40]), ids, ["a", "b"])
    chunks = pd.concat([pipe._geoshapley_frame(explainer.explain(X.iloc[i:min(i + 15, 40)]), ids[i:i + 15], ["a", "b"])
                        for i in range(0, 40, 15)], ignore_index=True)
    pd.testing.assert_frame_equal(whole, chunks, check_exact=False, rtol=1e-9, atol=1e-12)
