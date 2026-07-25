from __future__ import annotations

from generatore_territori.topology import (
    TopologyAnomaly,
    TopologyErrorVector,
    TopologyReport,
)
from generatore_territori.validation import (
    ResidualDecisionRule,
    assess_residual_quality,
)


def _vector(
    disconnected: int,
    islands: int,
    shapes: int,
    interlocks: int,
    fragments: int,
    nuclei: int = 0,
) -> TopologyErrorVector:
    return TopologyErrorVector(
        disconnected,
        islands,
        shapes,
        interlocks,
        fragments,
        nuclei,
        0,
        0.0,
        0.0,
    )


def _report(vector: TopologyErrorVector, anomalies: list[TopologyAnomaly]) -> TopologyReport:
    return TopologyReport(vector, anomalies, {}, {}, [], {}, {})


def test_reviewed_coverage_keeps_raw_vector_and_actionable_units_visible() -> None:
    anomalies = [
        TopologyAnomaly("severe_island", 1.0, (0, 1), (row,))
        for row in range(7)
    ]
    anomalies.extend(
        [
            TopologyAnomaly(
                "street_alternation",
                1.0,
                (2, 3),
                street="via baroni",
                details={"alternating_windows": 1},
            ),
            TopologyAnomaly(
                "street_fragmentation",
                7.0,
                (2, 3),
                street="via baroni",
                details={"fragmentations": 7},
            ),
            TopologyAnomaly(
                "street_fragmentation",
                1.0,
                (4, 5),
                street="via missaglia",
                details={"fragmentations": 1},
            ),
        ]
    )
    rules = (
        ResidualDecisionRule(
            "baroni",
            "accepted_exception",
            "corridoio lungo verificato",
            kinds=("street_alternation", "street_fragmentation"),
            street="via baroni",
        ),
        ResidualDecisionRule(
            "missaglia",
            "accepted_exception",
            "civici indivisibili e duplicati auditati",
            kinds=("street_fragmentation",),
            street="via missaglia",
        ),
        ResidualDecisionRule(
            "san_giacomo",
            "data_quality_blocked",
            "coordinate da verificare",
            kinds=("severe_island",),
            address_contains=("Via Critica",),
        ),
    )
    assessment = assess_residual_quality(
        _vector(3, 30, 10, 7, 41),
        _report(_vector(0, 7, 0, 1, 8), anomalies),
        rules=rules,
        address_for_row=lambda row: "Via Via Critica 4" if row == 3 else f"Via {row}",
    )

    assert assessment.baseline_priority_units == 91
    assert assessment.final_priority_units == 16
    assert assessment.resolved_units == 75
    assert assessment.accepted_exception_units == 9
    assert assessment.data_quality_blocked_units == 1
    assert assessment.actionable_units == 6
    assert assessment.raw_reduction_percent == 82.418
    assert assessment.reviewed_coverage_percent == 93.407
    assert assessment.target_90_met
    assert not assessment.target_95_met


def test_percentage_never_hides_a_disconnected_territory() -> None:
    anomaly = TopologyAnomaly("disconnected_component", 1.0, (0, 1), (0,))
    assessment = assess_residual_quality(
        _vector(2, 0, 0, 0, 0),
        _report(_vector(1, 0, 0, 0, 0), [anomaly]),
        rules=(
            ResidualDecisionRule(
                "invalid_override",
                "accepted_exception",
                "non deve superare il gate rigido",
                kinds=("disconnected_component",),
            ),
        ),
    )

    assert assessment.reviewed_coverage_percent == 100.0
    assert not assessment.rigid_approved
    assert not assessment.target_90_met
    assert assessment.rigid_reasons == ("componenti disconnesse: 1",)
