from __future__ import annotations

import numpy as np

from generatore_territori.topology import analyze_assignment, build_topology_graph


def test_problem_window_includes_anchor_and_local_neighbor_territories() -> None:
    xy = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [20.0, 0.0],
            [20.0, 1.0],
            [21.0, 0.0],
            [22.0, 0.0],
        ]
    )
    graph = build_topology_graph(
        xy,
        ["alfa", "alfa", "beta", "beta", "gamma", "gamma"],
        max_neighbor_distance_m=2.1,
        component_radius_m=1.5,
        same_street_component_radius_m=2.0,
    )
    # Il territorio 0 ha una componente principale e un satellite immerso
    # fra i territori 1 e 2.
    report = analyze_assignment([0, 0, 0, 1, 1, 2], graph)
    window = next(
        window
        for window in report.problem_windows
        if "disconnected_component" in window.anomaly_kinds
    )

    assert 0 in window.territories
    assert len(window.territories) >= 2
    assert len(window.territories) <= 6
    assert 2 in window.row_ids


def test_windows_are_deterministic() -> None:
    xy = np.array([[float(index), 0.0] for index in range(6)])
    graph = build_topology_graph(
        xy,
        ["asse"] * 6,
        max_neighbor_distance_m=2.0,
        component_radius_m=1.1,
        same_street_component_radius_m=1.1,
    )
    assignment = [0, 1, 0, 1, 0, 1]

    first = analyze_assignment(assignment, graph).to_dict()["problem_windows"]
    second = analyze_assignment(assignment, graph).to_dict()["problem_windows"]
    assert first == second
