from __future__ import annotations

import numpy as np

from generatore_territori.topology import analyze_assignment, build_topology_graph


def test_refinement_components_detects_a_satellite(legacy_module) -> None:
    xy = np.array([[0.0, 0.0], [20.0, 0.0], [3_000.0, 0.0]])
    streets = np.array(["via a", "via a", "via b"])
    components = legacy_module.refinement_components([0, 1, 2], xy, streets)
    assert sorted(sorted(component) for component in components) == [[0, 1], [2]]


def test_topology_report_detects_disconnected_component() -> None:
    xy = np.array([[0.0, 0.0], [20.0, 0.0], [1_000.0, 0.0]])
    graph = build_topology_graph(xy, ["via alfa", "via alfa", "via beta"])
    report = analyze_assignment([0, 0, 0], graph, weights=[50, 50, 10])

    assert report.error_vector.disconnected_components == 1
    assert report.global_metrics["disconnected_territories"] == 1
    assert any(anomaly.kind == "disconnected_component" for anomaly in report.anomalies)


def test_single_embedded_island_is_detected() -> None:
    xy = np.array(
        [
            [0.0, 0.0],
            [-1.0, 0.0],
            [1.0, 0.0],
            [0.0, -1.0],
            [0.0, 1.0],
        ]
    )
    graph = build_topology_graph(
        xy,
        ["centro", "anello", "anello", "anello", "anello"],
        max_neighbor_distance_m=2.0,
        component_radius_m=1.5,
        same_street_component_radius_m=1.5,
    )
    report = analyze_assignment([0, 1, 1, 1, 1], graph)

    assert report.error_vector.severe_islands >= 1
    assert any(anomaly.kind == "severe_island" and anomaly.row_ids == (0,) for anomaly in report.anomalies)


def test_large_indivisible_single_civic_is_motivated_not_counted_as_island() -> None:
    xy = np.array(
        [
            [0.0, 0.0],
            [-1.0, 0.0],
            [1.0, 0.0],
            [0.0, -1.0],
            [0.0, 1.0],
        ]
    )
    graph = build_topology_graph(
        xy,
        ["condominio", "anello", "anello", "anello", "anello"],
        max_neighbor_distance_m=2.0,
        component_radius_m=1.5,
        same_street_component_radius_m=1.5,
    )
    report = analyze_assignment(
        [0, 1, 1, 1, 1],
        graph,
        weights=[168, 40, 40, 40, 40],
        target_families=150,
    )

    assert report.error_vector.severe_islands == 0
    assert report.global_metrics["indivisible_single_civic_territories"] == [
        {
            "territory": 0,
            "territory_number": 1,
            "row": 0,
            "families": 168,
            "reason": (
                "un solo civico raggiunge almeno l'80% del target; "
                "nucleo edilizio indivisibile"
            ),
        }
    ]


def test_adjacent_low_coherence_civics_are_one_island_block() -> None:
    xy = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [-300.0, 0.0],
            [-1.0, 0.0],
            [2.0, 0.0],
            [0.0, 1.0],
            [1.0, -1.0],
        ]
    )
    graph = build_topology_graph(
        xy,
        ["via blocco", "via blocco", "nucleo", "via blocco", "via blocco", "via blocco", "via blocco"],
        [10, 12, 1, 8, 14, 16, 18],
        max_neighbor_distance_m=400.0,
    )
    report = analyze_assignment([0, 0, 0, 1, 1, 1, 1], graph)

    islands = [anomaly for anomaly in report.anomalies if anomaly.kind == "severe_island"]
    assert report.error_vector.severe_islands == 1
    assert islands[0].row_ids == (0, 1)
    assert islands[0].details["block_size"] == 2


def test_compact_territory_whose_whole_mass_has_low_coherence_is_not_a_satellite() -> None:
    xy = np.array(
        [
            [0.0, 0.0],
            [20.0, 0.0],
            [-5.0, 0.0],
            [25.0, 0.0],
            [0.0, 5.0],
            [20.0, -5.0],
        ]
    )
    graph = build_topology_graph(
        xy,
        ["nucleo a", "nucleo b", "esterno", "esterno", "esterno", "esterno"],
        [1, 1, 1, 2, 3, 4],
        max_neighbor_distance_m=100.0,
    )
    report = analyze_assignment(
        [0, 0, 1, 1, 1, 1],
        graph,
        weights=[65, 60, 40, 40, 40, 40],
    )

    assert report.error_vector.severe_islands == 0
    clusters = report.global_metrics["territory_level_low_coherence_clusters"]
    assert len(clusters) == 1
    assert clusters[0]["territory"] == 0
    assert clusters[0]["family_share"] == 1.0
    assert clusters[0]["rows"] == [0, 1]


def test_cross_zone_civic_split_is_audited_without_inventing_street_fragmentation() -> None:
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    graph = build_topology_graph(
        xy,
        ["via audit"] * 4,
        [1, 3, 3, 5],
        max_neighbor_distance_m=100.0,
    )
    report = analyze_assignment([0, 1, 0, 0], graph, weights=[40, 10, 20, 40])

    assert report.global_metrics["coincident_civic_assignment_splits_audited"] == 1
    assert report.streets["via audit"].fragmentations == 0


def test_street_continuity_starts_a_new_segment_after_large_geometric_gap() -> None:
    xy = np.array([[0.0, 0.0], [20.0, 0.0], [1_000.0, 0.0], [1_020.0, 0.0]])
    graph = build_topology_graph(
        xy,
        ["via lunga"] * 4,
        [1, 3, 5, 7],
        street_segment_gap_m=300.0,
    )
    report = analyze_assignment([0, 1, 0, 1], graph)

    assert graph.street_segments["via lunga"] == [[0, 1], [2, 3]]
    assert report.streets["via lunga"].fragmentations == 0


def test_peninsula_requires_a_narrow_internal_bridge_and_external_support() -> None:
    xy = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [3.0, 0.0],
            [4.0, 0.0],
            [4.0, 1.0],
            [4.0, -1.0],
            [5.0, 0.0],
        ]
    )
    graph = build_topology_graph(
        xy,
        ["asse"] * 5 + ["esterno"] * 3,
        max_neighbor_distance_m=2.1,
        component_radius_m=1.1,
        same_street_component_radius_m=1.1,
    )
    report = analyze_assignment([0, 0, 0, 0, 0, 1, 1, 1], graph)

    assert any(anomaly.kind == "peninsula" and 4 in anomaly.row_ids for anomaly in report.anomalies)
    assert report.error_vector.peninsulas_and_holes >= 1


def test_surrounded_foreign_point_is_a_hole() -> None:
    xy = np.array(
        [
            [0.0, 0.0],
            [-1.0, 0.0],
            [1.0, 0.0],
            [0.0, -1.0],
            [0.0, 1.0],
        ]
    )
    graph = build_topology_graph(
        xy,
        ["centro", "nord", "sud", "est", "ovest"],
        max_neighbor_distance_m=1.5,
        component_radius_m=1.5,
        same_street_component_radius_m=1.5,
    )
    report = analyze_assignment([1, 0, 0, 0, 0], graph)

    holes = [anomaly for anomaly in report.anomalies if anomaly.kind == "hole"]
    assert len(holes) == 1
    assert holes[0].row_ids == (0,)


def test_locked_nucleus_and_barrier_violations_are_explicit() -> None:
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    graph = build_topology_graph(xy, ["nucleo"] * 3, max_neighbor_distance_m=2.0)
    report = analyze_assignment(
        [0, 1, 1],
        graph,
        locked_blocks=[[0, 1]],
        barrier_pairs=[(1, 2)],
    )

    assert report.error_vector.nucleus_barrier_violations == 2
    assert {anomaly.kind for anomaly in report.anomalies} >= {
        "locked_block_split",
        "barrier_crossing",
    }
