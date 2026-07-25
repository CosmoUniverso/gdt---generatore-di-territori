from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from generatore_territori.topology import (
    TopologyValidationError,
    analyze_assignment,
    assert_release_topology,
    build_topology_graph,
    evaluate_candidate,
)


def test_natural_110_200_beats_balanced_but_disconnected_150_160() -> None:
    xy = np.array(
        [
            [0.0, 0.0],
            [20.0, 0.0],
            [40.0, 0.0],
            [1_000.0, 0.0],
            [1_020.0, 0.0],
            [1_040.0, 0.0],
        ]
    )
    weights = np.array([50, 50, 10, 50, 50, 100])
    graph = build_topology_graph(xy, ["ovest"] * 3 + ["est"] * 3)
    intertwined = np.array([0, 1, 1, 1, 1, 0])  # 150 / 160, entrambi disconnessi
    natural = np.array([0, 0, 0, 1, 1, 1])  # 110 / 200, due nuclei naturali

    intertwined_report = analyze_assignment(intertwined, graph, weights=weights)
    natural_report = analyze_assignment(natural, graph, weights=weights)
    assert intertwined_report.error_vector.family_balance_mse < natural_report.error_vector.family_balance_mse
    assert natural_report.error_vector < intertwined_report.error_vector

    accepted = evaluate_candidate(intertwined, natural, graph, weights=weights)
    rejected = evaluate_candidate(natural, intertwined, graph, weights=weights)
    assert accepted.accepted
    assert accepted.first_changed_metric == "disconnected_components"
    assert not rejected.accepted


def test_release_verifier_rejects_disconnected_ordinary_territory() -> None:
    xy = np.array([[0.0, 0.0], [1_000.0, 0.0]])
    graph = build_topology_graph(xy, ["alfa", "beta"])
    report = analyze_assignment([0, 0], graph)

    with pytest.raises(TopologyValidationError, match="componenti disconnesse"):
        assert_release_topology(report)


def test_special_sparse_territory_is_an_explicit_exception() -> None:
    xy = np.array([[0.0, 0.0], [1_000.0, 0.0]])
    graph = build_topology_graph(xy, ["cascina uno", "cascina due"])
    report = analyze_assignment([7, 7], graph, special_groups={7})

    assert report.error_vector.disconnected_components == 0
    assert_release_topology(report)


def test_latent_peninsula_is_measured_before_disconnected_satellite_is_removed() -> None:
    xy = np.array(
        [
            [0.0, 0.0],
            [0.0, 80.0],
            [80.0, 0.0],
            [80.0, 80.0],
            [160.0, 40.0],
            [260.0, 40.0],
            [1_200.0, 0.0],
            [250.0, 0.0],
            [250.0, 80.0],
        ]
    )
    graph = build_topology_graph(
        xy,
        ["asse"] * 7 + ["esterno", "esterno"],
        list(range(1, 10)),
        max_neighbor_distance_m=260.0,
        component_radius_m=125.0,
        same_street_component_radius_m=125.0,
    )
    before = analyze_assignment([0, 0, 0, 0, 0, 0, 0, 1, 1], graph)
    after = analyze_assignment([0, 0, 0, 0, 0, 0, 2, 1, 1], graph, special_groups={2})

    assert before.error_vector.disconnected_components == 1
    assert after.error_vector.disconnected_components == 0
    assert before.error_vector.peninsulas_and_holes >= 1
    assert after.error_vector.peninsulas_and_holes == before.error_vector.peninsulas_and_holes


def _disconnected_legacy_result(legacy_module):
    data = pd.DataFrame(
        {
            "N. famiglie": [60, 60],
            "Via": ["Via Alfa", "Via Beta"],
            "Civico": [1, 1],
            "_x": [0.0, 1_000.0],
            "_y": [0.0, 0.0],
        }
    )
    model = legacy_module.WalkingModel(
        distances_m=np.array([[0.0, 1_000.0], [1_000.0, 0.0]], dtype=float),
        actual_routes=np.ones((2, 2), dtype=bool),
        connector_m=np.zeros(2, dtype=float),
        graph_source="synthetic",
        address_hash="synthetic",
    )
    return legacy_module.GenerationResult(
        data=data,
        groups=[[0, 1]],
        group_blocks=["Sintetico"],
        model=model,
        corrections=[],
        duplicate_audit=[],
        geocode_audit=[],
        planning_audit=[],
        warnings=[],
        stats={},
    )


def test_legacy_engine_records_topology_without_hiding_failure(legacy_module) -> None:
    result = _disconnected_legacy_result(legacy_module)
    legacy_module.verify_result(result, legacy_module.Settings(strict_topology=False))

    assert result.stats["topology_error_vector"]["disconnected_components"] == 1
    assert any("NON APPROVABILE" in warning for warning in result.warnings)


def test_legacy_strict_mode_blocks_disconnected_export(legacy_module) -> None:
    result = _disconnected_legacy_result(legacy_module)
    with pytest.raises(RuntimeError, match="componenti disconnesse ordinarie: 1"):
        legacy_module.verify_result(result, legacy_module.Settings(strict_topology=True))
