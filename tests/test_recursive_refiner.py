from __future__ import annotations

import numpy as np

from generatore_territori.refinement import RefinerConfig, refine_assignment
from generatore_territori.topology import build_topology_graph


def _walking(xy: np.ndarray) -> np.ndarray:
    delta = xy[:, None, :] - xy[None, :, :]
    return np.sqrt(np.sum(delta * delta, axis=2))


def _run(
    xy: np.ndarray,
    weights: np.ndarray,
    assignment: np.ndarray,
    streets: list[str],
    civics: list[int],
    **overrides: object,
):
    graph = build_topology_graph(xy, streets, civics)
    config = RefinerConfig(
        maximum_iterations=6,
        time_limit_s=20.0,
        maximum_proposals_per_iteration=80,
        allow_automatic_special_regions=False,
        **overrides,
    )
    return refine_assignment(
        assignment,
        graph,
        weights=weights,
        walking_distances_m=_walking(xy),
        config=config,
    )


def test_disconnected_component_is_transferred_as_one_natural_block() -> None:
    xy = np.array(
        [[0.0, 0.0], [20.0, 0.0], [1_000.0, 0.0], [1_000.0, 10.0], [1_020.0, 10.0]]
    )
    weights = np.array([60, 60, 10, 60, 60])
    initial = np.array([0, 0, 0, 1, 1])

    result = _run(
        xy,
        weights,
        initial,
        ["nucleo", "nucleo", "satellite", "destinazione", "destinazione"],
        [1, 2, 1, 1, 2],
    )

    assert result.final_report.error_vector.disconnected_components == 0
    assert result.assignment[2] == 1
    assert any(entry.outcome == "accepted" and entry.kind == "component_transfer" for entry in result.audit)


def test_truly_isolated_small_component_becomes_explicit_special_region() -> None:
    xy = np.array(
        [[0.0, 0.0], [20.0, 0.0], [1_000.0, 0.0], [2_500.0, 0.0], [2_520.0, 0.0]]
    )
    weights = np.array([60, 60, 5, 60, 60])
    initial = np.array([0, 0, 0, 1, 1])
    graph = build_topology_graph(
        xy,
        ["nucleo", "nucleo", "cascina", "altro", "altro"],
        [1, 2, 1, 1, 2],
    )

    result = refine_assignment(
        initial,
        graph,
        weights=weights,
        walking_distances_m=_walking(xy),
        config=RefinerConfig(maximum_iterations=4, time_limit_s=20.0),
    )

    new_group = int(result.assignment[2])
    assert new_group not in {0, 1}
    assert new_group in result.special_groups
    assert result.special_labels[new_group].startswith("Territorio speciale:")
    assert result.final_report.error_vector.disconnected_components == 0
    assert any(entry.outcome == "accepted" and entry.kind == "automatic_special_region" for entry in result.audit)


def test_two_group_exchange_repairs_when_direct_transfer_breaks_capacity() -> None:
    xy = np.array(
        [
            [0.0, 0.0],
            [20.0, 0.0],
            [800.0, 0.0],
            [820.0, 0.0],
            [400.0, 0.0],
            [410.0, 0.0],
            [780.0, 0.0],
            [800.0, 10.0],
        ]
    )
    weights = np.array([48, 48, 32, 32, 32, 32, 48, 48])
    initial = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    result = _run(
        xy,
        weights,
        initial,
        ["a", "a", "sat", "sat", "ponte", "ponte", "b", "b"],
        [1, 2, 1, 2, 1, 2, 1, 2],
    )

    assert result.final_report.error_vector.disconnected_components == 0
    accepted = [entry for entry in result.audit if entry.outcome == "accepted"]
    assert accepted[0].kind == "component_exchange"
    assert set(accepted[0].territories) == {0, 1}


def test_three_group_rotation_is_used_when_every_pairwise_exchange_is_invalid() -> None:
    xy = np.array(
        [
            [0.0, 0.0],
            [20.0, 0.0],
            [1_280.0, 0.0],
            [1_290.0, 0.0],
            [400.0, 0.0],
            [410.0, 0.0],
            [800.0, 0.0],
            [810.0, 0.0],
            [1_000.0, 0.0],
            [1_010.0, 0.0],
            [1_280.0, 10.0],
            [1_290.0, 10.0],
        ]
    )
    weights = np.array([48, 48, 32, 32, 32, 32, 48, 48, 32, 32, 48, 48])
    initial = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])

    result = _run(
        xy,
        weights,
        initial,
        [
            "a-core",
            "a-core",
            "a-satellite",
            "a-satellite",
            "b-donor",
            "b-donor",
            "b-core",
            "b-core",
            "c-donor",
            "c-donor",
            "c-core",
            "c-core",
        ],
        [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2],
    )

    assert result.final_report.error_vector.disconnected_components == 0
    accepted = [entry for entry in result.audit if entry.outcome == "accepted"]
    assert accepted[0].kind == "three_group_rotation"
    assert set(accepted[0].territories) == {0, 1, 2}


def test_fragmented_street_is_repartitioned_into_contiguous_intervals() -> None:
    xy = np.array([[float(index * 20), 0.0] for index in range(9)])
    weights = np.array([40] * 9)
    initial = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])

    result = _run(
        xy,
        weights,
        initial,
        ["asse"] * 9,
        list(range(1, 10)),
    )

    assert result.final_report.streets["asse"].fragmentations == 0
    assert result.final_report.error_vector < result.initial_report.error_vector
    assert any(
        entry.outcome == "accepted"
        and entry.kind
        in {
            "street_repartition",
            "street_run_transfer",
            "street_run_exchange",
            "street_run_rotation",
        }
        for entry in result.audit
    )


def test_connected_boundary_island_is_moved_as_a_natural_block() -> None:
    xy = np.array(
        [
            [-400.0, 0.0],
            [-390.0, 0.0],
            [-380.0, 0.0],
            [0.0, 0.0],
            [-5.0, 0.0],
            [5.0, 0.0],
            [0.0, 5.0],
        ]
    )
    weights = np.array([40, 40, 40, 10, 40, 40, 40])
    initial = np.array([0, 0, 0, 0, 1, 1, 1])

    result = _run(
        xy,
        weights,
        initial,
        ["nucleo", "nucleo", "nucleo", "bordo", "bordo", "bordo", "bordo"],
        [1, 2, 3, 10, 9, 11, 13],
    )

    assert result.initial_report.error_vector.disconnected_components == 0
    assert result.initial_report.error_vector.severe_islands >= 1
    assert result.assignment[3] == 1
    assert result.final_report.error_vector.severe_islands < result.initial_report.error_vector.severe_islands
    assert any(
        entry.outcome == "accepted" and entry.kind == "anomaly_block_transfer"
        for entry in result.audit
    )


def test_short_a_b_a_street_run_is_repaired_as_a_block() -> None:
    xy = np.array(
        [
            [0.0, 0.0],
            [10.0, 0.0],
            [20.0, 0.0],
            [10.0, 1.0],
            [10.0, -1.0],
            [11.0, 1.0],
            [11.0, -1.0],
        ]
    )
    weights = np.array([60, 10, 60, 30, 30, 30, 30])
    initial = np.array([0, 1, 0, 1, 1, 1, 1])

    result = _run(
        xy,
        weights,
        initial,
        ["via breve", "via breve", "via breve", "nucleo", "nucleo", "nucleo", "nucleo"],
        [1, 3, 5, 1, 2, 3, 4],
    )

    assert result.initial_report.error_vector.severe_islands == 0
    assert result.initial_report.streets["via breve"].fragmentations == 1
    assert result.assignment[1] == 0
    assert result.final_report.streets["via breve"].fragmentations == 0
    assert any(
        entry.outcome == "accepted" and entry.kind == "street_run_transfer"
        for entry in result.audit
    )


def test_refinement_is_repeatable_and_visited_states_are_unique() -> None:
    xy = np.array([[float(index * 20), 0.0] for index in range(9)])
    weights = np.array([40] * 9)
    initial = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    arguments = (xy, weights, initial, ["asse"] * 9, list(range(1, 10)))

    first = _run(*arguments)
    second = _run(*arguments)

    assert np.array_equal(first.assignment, second.assignment)
    assert first.visited_states == second.visited_states
    assert len(first.visited_states) == len(set(first.visited_states))
    assert [entry.proposal_id for entry in first.audit] == [
        entry.proposal_id for entry in second.audit
    ]


def test_default_budget_is_iteration_based_for_repeatability() -> None:
    config = RefinerConfig()

    assert config.time_limit_s is None
    assert config.maximum_iterations > 3
