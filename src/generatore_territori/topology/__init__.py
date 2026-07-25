"""Metriche e verifiche topologiche indipendenti dal pianificatore."""

from .metrics import (
    CandidateDecision,
    ProblemWindow,
    TopologyAnomaly,
    TopologyErrorVector,
    TopologyGraph,
    TopologyReport,
    TopologyValidationError,
    analyze_assignment,
    assert_release_topology,
    build_problem_windows,
    build_topology_graph,
    compare_error_vectors,
    evaluate_candidate,
    territory_components,
)

__all__ = [
    "CandidateDecision",
    "ProblemWindow",
    "TopologyAnomaly",
    "TopologyErrorVector",
    "TopologyGraph",
    "TopologyReport",
    "TopologyValidationError",
    "analyze_assignment",
    "assert_release_topology",
    "build_problem_windows",
    "build_topology_graph",
    "compare_error_vectors",
    "evaluate_candidate",
    "territory_components",
]
