from __future__ import annotations

import numpy as np
import pandas as pd

from generatore_territori.export import export_topology_map
from generatore_territori.topology import analyze_assignment, build_topology_graph


def test_topology_map_has_distinct_areas_points_routes_and_anomalies(tmp_path) -> None:
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0]])
    data = pd.DataFrame(
        {
            "lat": [10.0, 10.00001, 10.0001],
            "lon": [20.0, 20.00001, 20.0001],
            "Indirizzo completo": ["Via Test 1", "Via Test 2", "Via Test 3"],
            "N. famiglie": [10, 20, 30],
            "Zona": ["Zona Sintetica"] * 3,
            "Via": ["Via Test", "Via Test", "Via Isolata"],
        }
    )
    graph = build_topology_graph(
        xy,
        data["Via"],
        max_neighbor_distance_m=2.0,
        component_radius_m=2.0,
        same_street_component_radius_m=2.0,
    )
    assignment = np.array([0, 0, 0])
    report = analyze_assignment(assignment, graph, weights=data["N. famiglie"])
    output = tmp_path / "topology.html"
    export_topology_map(
        data,
        assignment,
        graph,
        report,
        output,
        cells=[
            {
                "territory": 1,
                "row": 0,
                "polygon": [[10.0, 20.0], [10.0, 20.00002], [10.00002, 20.0]],
            }
        ],
        route_orders={0: [0, 1, 2]},
        anomaly_assessments={
            0: {
                "status": "accepted_exception",
                "rule_id": "synthetic_rule",
                "reason": "Eccezione sintetica visibile",
                "units": 1,
                "evidence": ["synthetic.json"],
            }
        },
    )

    document = output.read_text(encoding="utf-8")
    assert document.startswith("<!doctype html>")
    assert "Aree territoriali" in document
    assert "Civici" in document
    assert "Percorsi suggeriti" in document
    assert "Anomalie · ${kind}" in document
    assert "disconnected_component" in document
    assert "celle di prossimità/Voronoi" in document
    assert "Filtro territorio" in document
    assert "accepted_exception" in document
    assert "Eccezione sintetica visibile" in document
    assert "Classificazione residui" in document
