from __future__ import annotations

from typing import Any

from territori.config import MunicipalityConfig
from territori.domain import GateResult, PublicationDecision, RunStatus


def _gate(
    name: str,
    passed: bool,
    observed: Any,
    expected: str,
    reason: str,
    *,
    critical: bool = True,
) -> GateResult:
    return GateResult(
        name=name,
        passed=bool(passed),
        critical=critical,
        observed=observed,
        expected=expected,
        reason=reason,
    )


def evaluate_publication(
    report: dict[str, Any],
    config: MunicipalityConfig,
    *,
    coordinate_summary: dict[str, Any],
    determinism: dict[str, Any] | None = None,
    tests: dict[str, Any] | None = None,
    outputs_valid: bool = True,
    manual_cases: int | None = None,
) -> PublicationDecision:
    dataset = report.get("dataset", {})
    topology = report.get("final_topology", {})
    vector = topology.get("error_vector", {})
    quality = report.get("quality_assessment", {})
    rigid = report.get("rigid_verification", {})
    targets = config.payload["targets"]
    gates = [
        _gate(
            "families_conserved",
            dataset.get("families_assigned") == dataset.get("families_valid"),
            [dataset.get("families_assigned"), dataset.get("families_valid")],
            "assegnate == valide",
            "Nessuna famiglia deve essere persa o duplicata.",
        ),
        _gate(
            "units_conserved",
            dataset.get("rows_assigned") == dataset.get("rows_after_merge"),
            [dataset.get("rows_assigned"), dataset.get("rows_after_merge")],
            "assegnate == valide dopo merge",
            "Ogni unità valida deve comparire una sola volta.",
        ),
        _gate(
            "ordinary_connectivity",
            vector.get("disconnected_components", 1) == 0,
            vector.get("disconnected_components"),
            "0",
            "Nessun territorio ordinario disconnesso.",
        ),
        _gate(
            "holes",
            vector.get("peninsulas_and_holes", 1) == 0,
            vector.get("peninsulas_and_holes"),
            "0",
            "Nessun buco o penisola prioritaria residua.",
        ),
        _gate(
            "nuclei_and_barriers",
            vector.get("nucleus_barrier_violations", 1) == 0,
            vector.get("nucleus_barrier_violations"),
            "0",
            "Nessun nucleo o barriera rigida violata.",
        ),
        _gate(
            "rigid_verifier",
            rigid.get("approved") is True,
            rigid,
            "approved=true",
            "Il verificatore lessicografico rigido deve approvare.",
        ),
        _gate(
            "outputs_valid",
            outputs_valid,
            outputs_valid,
            "true",
            "Gli output devono essere leggibili e privi di errori noti.",
        ),
    ]

    coordinate_threshold = float(
        config.payload.get("coordinate_quality", {}).get(
            "minimum_publishable_percent", 99.0
        )
    )
    gates.append(
        _gate(
            "coordinate_quality",
            coordinate_summary.get("acceptable_percent", 0.0) >= coordinate_threshold,
            coordinate_summary.get("acceptable_percent"),
            f">= {coordinate_threshold}",
            "La quota di coordinate verificate/affidabili/plausibili deve superare la soglia.",
        )
    )

    weighted = float(quality.get("reviewed_coverage_percent", 0.0))
    min_autonomy = float(targets.get("minimum_weighted_autonomy_percent", 95.0))
    gates.append(
        _gate(
            "weighted_autonomy",
            weighted >= min_autonomy,
            weighted,
            f">= {min_autonomy}",
            "Autonomia ponderata calcolata sui residui prioritari.",
            critical=False,
        )
    )
    if manual_cases is None:
        manual_cases = int(quality.get("actionable_units", 0)) + int(
            coordinate_summary.get("human_review_required", 0)
        )
    max_manual = int(targets.get("maximum_manual_cases", 4))
    gates.append(
        _gate(
            "manual_case_limit",
            manual_cases <= max_manual,
            manual_cases,
            f"<= {max_manual}",
            "Numero di casi che richiedono intervento umano.",
            critical=False,
        )
    )

    determinism = determinism or {}
    gates.append(
        _gate(
            "determinism",
            determinism.get("verified") is True,
            determinism,
            "verified=true",
            "Excel e HTML devono coincidere byte per byte in due run indipendenti.",
        )
    )
    tests = tests or {}
    gates.append(
        _gate(
            "mandatory_tests",
            tests.get("passed") is True,
            tests,
            "passed=true",
            "Le suite obbligatorie devono risultare eseguite e superate.",
        )
    )

    failed_critical = [gate for gate in gates if gate.critical and not gate.passed]
    reasons = [gate.reason for gate in gates if not gate.passed]
    if any(gate.name in {"families_conserved", "units_conserved", "ordinary_connectivity", "holes", "nuclei_and_barriers", "rigid_verifier", "outputs_valid"} for gate in failed_critical):
        status = RunStatus.FAILED
    elif not next(g for g in gates if g.name == "coordinate_quality").passed:
        status = RunStatus.NEEDS_DATA_FIX
    elif (
        quality.get("actionable_units", 0)
        or coordinate_summary.get("human_review_required", 0)
        or any(item.get("status") == "accepted_exception" for item in quality.get("items", []))
    ):
        status = RunStatus.NEEDS_REVIEW
    elif failed_critical:
        status = RunStatus.OPERATIONAL
    elif all(gate.passed for gate in gates):
        status = RunStatus.PUBLISHABLE
    else:
        status = RunStatus.OPERATIONAL
    return PublicationDecision(
        status=status,
        publishable=status is RunStatus.PUBLISHABLE,
        gates=gates,
        reasons=reasons,
    )
