"""Evidence-package tests."""

from __future__ import annotations

import pytest

from dashboard.data.loader import load_hull_bundle
from dashboard.llm.evidence_builder import build_evidence


def test_hh_cluster_is_not_automatically_large_magnitude():
    bundle = load_hull_bundle()
    evidence = build_evidence(
        bundle,
        stakeholder_id="researcher",
        current_map_view="spatial_pattern",
        scope="lsoa",
        selected_lsoa="E01033109",
    )
    selected = evidence["selected_lsoa"]
    assert selected["spatial_pattern"]["class"] == "HH"
    assert selected["geo_magnitude_class"] in {"modest", "moderate"}
    assert selected["geo_sensitivity_abs"] < 5


def test_unknown_output_mode_is_rejected():
    bundle = load_hull_bundle()
    with pytest.raises(ValueError):
        build_evidence(
            bundle,
            stakeholder_id="manager",
            current_map_view="geo_sensitivity",
            scope="overall",
            selected_lsoa=None,
            output_mode="essay_mode",
        )
