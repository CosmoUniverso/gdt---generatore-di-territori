from __future__ import annotations

import numpy as np

from generatore_territori.topology import analyze_assignment, build_topology_graph


def test_abab_alternation_and_street_fragments_are_separate_metrics() -> None:
    xy = np.array([[float(index), 0.0] for index in range(8)])
    graph = build_topology_graph(
        xy,
        ["via sintetica"] * 8,
        civics=list(range(1, 9)),
        max_neighbor_distance_m=2.0,
        component_radius_m=1.1,
        same_street_component_radius_m=1.1,
    )
    report = analyze_assignment([0, 0, 1, 1, 0, 0, 1, 1], graph)
    street = report.streets["via sintetica"]

    assert street.run_territories in {(0, 1, 0, 1), (1, 0, 1, 0)}
    assert street.alternating_windows == 1
    assert street.fragmentations == 2
    assert report.error_vector.topological_interlocks == 1
    assert report.error_vector.street_fragmentations == 2


def test_contiguous_split_has_no_reentry() -> None:
    xy = np.array([[float(index), 0.0] for index in range(8)])
    graph = build_topology_graph(
        xy,
        ["via sintetica"] * 8,
        civics=list(range(1, 9)),
        max_neighbor_distance_m=2.0,
        component_radius_m=1.1,
        same_street_component_radius_m=1.1,
    )
    report = analyze_assignment([0, 0, 0, 0, 1, 1, 1, 1], graph)

    assert report.error_vector.topological_interlocks == 0
    assert report.error_vector.street_fragmentations == 0
    assert report.streets["via sintetica"].transitions == 1
