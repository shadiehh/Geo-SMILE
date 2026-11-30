"""Data-layer tests for the Hull stakeholder dashboard."""

from __future__ import annotations

from dashboard.data.loader import load_hull_bundle, run_diagnostics, top_features_for_lsoa
from dashboard.data.schema import LSOA_ID, is_location_feature


def test_lsoa_join_is_one_to_one():
    bundle = load_hull_bundle()
    assert len(bundle.lsoa) == 168
    assert bundle.lsoa[LSOA_ID].is_unique
    assert bundle.geometry[LSOA_ID].is_unique
    assert set(bundle.lsoa[LSOA_ID]) == set(bundle.geometry[LSOA_ID].astype(str))
    assert bundle.diagnostics["unmatched_results"] == []
    assert bundle.diagnostics["unmatched_polygons"] == []
    assert bundle.diagnostics["negative_geo_preserved"] is True


def test_top10_excludes_coordinates_and_ranks_by_abs():
    bundle = load_hull_bundle()
    code = str(bundle.lsoa.iloc[0][LSOA_ID])
    top = top_features_for_lsoa(bundle.local_features, code, k=10)
    assert len(top) == 10
    assert [r["feature_rank"] for r in top] == list(range(1, 11))
    abs_vals = [r["abs_value"] for r in top]
    assert abs_vals == sorted(abs_vals, reverse=True)
    assert not any(is_location_feature(r["feature"]) for r in top)
    assert all("centroid_longitude" != r["feature"] for r in top)
    assert all("centroid_latitude" != r["feature"] for r in top)
    signs = [r["feature_value"] for r in top]
    assert any(v < 0 for v in signs) or any(v > 0 for v in signs)


def test_diagnostics_reports_missing_adjusted_p():
    diag = run_diagnostics()
    assert diag["local_p_adjusted"] == "not available in published LISA table"
    assert diag["pattern_scale"] == "not established"
    assert diag["sample_top10_location_leak"] == []
