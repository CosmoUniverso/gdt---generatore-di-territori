"""Copertura dei residui senza nascondere il vettore topologico.

La percentuale qui prodotta non è un ``Naturalness Score``. Indica quante
unità prioritarie della baseline sono state eliminate oppure classificate con
una decisione esplicita e tracciabile. Il vettore grezzo, le unità ancora
azionabili e gli errori rigidi restano sempre visibili separatamente.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

from generatore_territori.topology import (
    TopologyAnomaly,
    TopologyErrorVector,
    TopologyReport,
)


ResidualStatus = Literal[
    "actionable",
    "accepted_exception",
    "data_quality_blocked",
]

PRIORITY_METRICS = (
    "disconnected_components",
    "severe_islands",
    "peninsulas_and_holes",
    "topological_interlocks",
    "street_fragmentations",
    "nucleus_barrier_violations",
)


def _normalise(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = text.encode("ascii", "ignore").decode("ascii").casefold()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def priority_error_units(vector: TopologyErrorVector | Mapping[str, Any]) -> int:
    """Somma le sei classi prioritarie lasciando fuori le metriche subordinate."""

    if isinstance(vector, TopologyErrorVector):
        payload: Mapping[str, Any] = vector.to_dict()
    else:
        payload = vector
    return sum(int(payload.get(name, 0)) for name in PRIORITY_METRICS)


def _anomaly_units(anomaly: TopologyAnomaly) -> int:
    if anomaly.kind == "street_fragmentation":
        return max(1, int(anomaly.details.get("fragmentations", 1)))
    if anomaly.kind == "street_alternation":
        return max(1, int(anomaly.details.get("alternating_windows", 1)))
    return 1


@dataclass(frozen=True)
class ResidualDecisionRule:
    rule_id: str
    status: ResidualStatus
    reason: str
    kinds: tuple[str, ...] = ()
    street: str = ""
    address_contains: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()

    def matches(
        self,
        anomaly: TopologyAnomaly,
        addresses: Sequence[str],
    ) -> bool:
        if self.kinds and anomaly.kind not in self.kinds:
            return False
        if self.street and _normalise(anomaly.street) != _normalise(self.street):
            return False
        if self.address_contains:
            normalised_addresses = [_normalise(address) for address in addresses]
            if not any(
                _normalise(fragment) in address
                for fragment in self.address_contains
                for address in normalised_addresses
            ):
                return False
        return True


@dataclass(frozen=True)
class ResidualAssessmentItem:
    anomaly_index: int
    kind: str
    units: int
    status: ResidualStatus
    rule_id: str
    reason: str
    street: str
    territories: tuple[int, ...]
    row_ids: tuple[int, ...]
    addresses: tuple[str, ...]
    evidence: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["territories"] = list(self.territories)
        payload["territory_numbers"] = [group + 1 for group in self.territories]
        payload["row_ids"] = list(self.row_ids)
        payload["addresses"] = list(self.addresses)
        payload["evidence"] = list(self.evidence)
        return payload


@dataclass(frozen=True)
class QualityAssessment:
    baseline_priority_units: int
    final_priority_units: int
    resolved_units: int
    accepted_exception_units: int
    data_quality_blocked_units: int
    actionable_units: int
    raw_reduction_percent: float
    reviewed_coverage_percent: float
    target_90_met: bool
    target_95_met: bool
    rigid_approved: bool
    rigid_reasons: tuple[str, ...]
    items: tuple[ResidualAssessmentItem, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["rigid_reasons"] = list(self.rigid_reasons)
        payload["items"] = [item.to_dict() for item in self.items]
        payload["definition"] = {
            "raw_reduction_percent": (
                "percentuale di unità prioritarie eliminate rispetto alla baseline"
            ),
            "reviewed_coverage_percent": (
                "percentuale di unità baseline eliminate o classificate con una "
                "regola esplicita; non sostituisce il vettore topologico"
            ),
            "release_gate": (
                "gli errori rigidi (disconnessioni e nuclei/barriere) non possono "
                "essere compensati da alcuna percentuale"
            ),
        }
        return payload


def load_residual_decision_rules(path: Path | str) -> tuple[ResidualDecisionRule, ...]:
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    rules = payload.get("rules", [])
    output: list[ResidualDecisionRule] = []
    valid_statuses = {"accepted_exception", "data_quality_blocked"}
    for position, raw in enumerate(rules):
        status = str(raw.get("status", ""))
        if status not in valid_statuses:
            raise ValueError(
                f"Regola residua {position}: status deve essere uno di {sorted(valid_statuses)}"
            )
        match = raw.get("match", {})
        rule_id = str(raw.get("id", "")).strip()
        reason = str(raw.get("reason", "")).strip()
        if not rule_id or not reason:
            raise ValueError(f"Regola residua {position}: id e reason sono obbligatori")
        output.append(
            ResidualDecisionRule(
                rule_id=rule_id,
                status=status,  # type: ignore[arg-type]
                reason=reason,
                kinds=tuple(str(value) for value in match.get("kinds", ())),
                street=str(match.get("street", "")),
                address_contains=tuple(
                    str(value) for value in match.get("address_contains", ())
                ),
                evidence=tuple(str(value) for value in raw.get("evidence", ())),
            )
        )
    return tuple(output)


def assess_residual_quality(
    baseline_vector: TopologyErrorVector | Mapping[str, Any],
    final_report: TopologyReport,
    *,
    rules: Iterable[ResidualDecisionRule] = (),
    address_for_row: Callable[[int], str] | None = None,
) -> QualityAssessment:
    """Classifica ogni residuo e calcola copertura grezza e revisionata."""

    baseline_units = priority_error_units(baseline_vector)
    final_units = priority_error_units(final_report.error_vector)
    if baseline_units < final_units:
        raise ValueError(
            f"la baseline ({baseline_units}) non può avere meno unità del finale ({final_units})"
        )
    configured = tuple(rules)
    items: list[ResidualAssessmentItem] = []
    for index, anomaly in enumerate(final_report.anomalies):
        units = _anomaly_units(anomaly)
        addresses = tuple(
            address_for_row(int(row)) if address_for_row is not None else f"Riga {row}"
            for row in anomaly.row_ids
        )
        matched = next(
            (rule for rule in configured if rule.matches(anomaly, addresses)),
            None,
        )
        if matched is None:
            status: ResidualStatus = "actionable"
            rule_id = ""
            reason = "Residuo non ancora risolto né approvato come eccezione"
            evidence: tuple[str, ...] = ()
        else:
            status = matched.status
            rule_id = matched.rule_id
            reason = matched.reason
            evidence = matched.evidence
        items.append(
            ResidualAssessmentItem(
                anomaly_index=index,
                kind=anomaly.kind,
                units=units,
                status=status,
                rule_id=rule_id,
                reason=reason,
                street=anomaly.street,
                territories=anomaly.territories,
                row_ids=anomaly.row_ids,
                addresses=addresses,
                evidence=evidence,
            )
        )

    item_units = sum(item.units for item in items)
    if item_units != final_units:
        raise ValueError(
            "Le anomalie serializzate non riconciliano il vettore prioritario: "
            f"{item_units} != {final_units}"
        )
    exception_units = sum(
        item.units for item in items if item.status == "accepted_exception"
    )
    blocked_units = sum(
        item.units for item in items if item.status == "data_quality_blocked"
    )
    actionable_units = sum(item.units for item in items if item.status == "actionable")
    resolved_units = baseline_units - final_units
    raw_reduction = (
        100.0 if baseline_units == 0 else 100.0 * resolved_units / baseline_units
    )
    reviewed = (
        100.0
        if baseline_units == 0
        else 100.0 * (baseline_units - actionable_units) / baseline_units
    )
    rigid_reasons: list[str] = []
    if final_report.error_vector.disconnected_components:
        rigid_reasons.append(
            f"componenti disconnesse: {final_report.error_vector.disconnected_components}"
        )
    if final_report.error_vector.nucleus_barrier_violations:
        rigid_reasons.append(
            "violazioni nuclei/barriere: "
            f"{final_report.error_vector.nucleus_barrier_violations}"
        )
    return QualityAssessment(
        baseline_priority_units=baseline_units,
        final_priority_units=final_units,
        resolved_units=resolved_units,
        accepted_exception_units=exception_units,
        data_quality_blocked_units=blocked_units,
        actionable_units=actionable_units,
        raw_reduction_percent=round(raw_reduction, 3),
        reviewed_coverage_percent=round(reviewed, 3),
        target_90_met=reviewed >= 90.0 and not rigid_reasons,
        target_95_met=reviewed >= 95.0 and not rigid_reasons,
        rigid_approved=not rigid_reasons,
        rigid_reasons=tuple(rigid_reasons),
        items=tuple(items),
    )
