from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class OperationMode(str, Enum):
    STRICT = "strict"
    AUTOMATIC = "automatic"
    EXPLORATORY = "exploratory"


class CoordinateStatus(str, Enum):
    VERIFIED = "verified"
    HIGH_CONFIDENCE = "high_confidence"
    PLAUSIBLE = "plausible"
    SUSPICIOUS = "suspicious"
    INVALID = "invalid"
    MISSING = "missing"


class RunStatus(str, Enum):
    FAILED = "FAILED"
    NEEDS_DATA_FIX = "NEEDS_DATA_FIX"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    OPERATIONAL = "OPERATIONAL"
    PUBLISHABLE = "PUBLISHABLE"


@dataclass(frozen=True)
class Diagnostic:
    code: str
    severity: str
    message: str
    row: int | None = None
    column: str | None = None
    value: Any = None
    suggested_fix: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CoordinateAssessment:
    row: int
    address: str
    street: str
    latitude: float | None
    longitude: float | None
    status: CoordinateStatus
    confidence: float
    reasons: tuple[str, ...] = ()
    proposed_latitude: float | None = None
    proposed_longitude: float | None = None
    territory: int | None = None
    predicted_impact: str = ""
    recommended_action: str = ""
    human_approval_required: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["status"] = self.status.value
        return payload


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool
    critical: bool
    observed: Any
    expected: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PublicationDecision:
    status: RunStatus
    publishable: bool
    gates: list[GateResult] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "publishable": self.publishable,
            "gates": [gate.to_dict() for gate in self.gates],
            "reasons": self.reasons,
        }
