from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping


@dataclass(frozen=True, order=True)
class HardConstraintState:
    """Vincoli che non possono essere compensati da metriche morbide."""

    lost_families: int = 0
    duplicated_families: int = 0
    unassigned_units: int = 0
    multiply_assigned_units: int = 0
    split_indivisible_blocks: int = 0
    unapproved_disconnected_territories: int = 0
    silent_input_changes: int = 0

    @property
    def valid(self) -> bool:
        return all(value == 0 for value in asdict(self).values())

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True, order=True)
class LexicographicObjective:
    """Obiettivo a livelli: nessuna media può nascondere un errore geografico."""

    integrity: tuple[int, ...]
    connectivity: tuple[int, ...]
    geographic_validity: tuple[int, ...]
    walkability: tuple[float, ...]
    balance: tuple[float, ...]
    compactness: tuple[float, ...]
    aesthetics: tuple[float, ...]

    @classmethod
    def from_error_vector(
        cls,
        vector: Mapping[str, int | float],
        *,
        hard: HardConstraintState | None = None,
        stability_changes: int = 0,
        exception_severity: float = 0.0,
        coordinate_risk: float = 0.0,
    ) -> "LexicographicObjective":
        hard_state = hard or HardConstraintState()
        return cls(
            integrity=tuple(int(value) for value in hard_state.to_dict().values()),
            connectivity=(
                int(vector.get("disconnected_components", 0)),
                int(vector.get("severe_islands", 0)),
            ),
            geographic_validity=(
                int(vector.get("nucleus_barrier_violations", 0)),
                int(vector.get("peninsulas_and_holes", 0)),
                int(vector.get("topological_interlocks", 0)),
                int(round(exception_severity * 1_000_000)),
                int(round(coordinate_risk * 1_000_000)),
            ),
            walkability=(float(vector.get("walking_dispersion", 0.0)),),
            balance=(float(vector.get("family_balance_mse", 0.0)),),
            compactness=(float(vector.get("boundary_complexity", 0.0)),),
            aesthetics=(
                float(vector.get("street_fragmentations", 0.0)),
                float(stability_changes),
            ),
        )

    def to_dict(self) -> dict[str, list[int | float]]:
        return {key: list(value) for key, value in asdict(self).items()}


def compare_objectives(
    before: LexicographicObjective,
    after: LexicographicObjective,
) -> tuple[bool, str]:
    if any(after.integrity):
        return False, "vincolo rigido violato"
    if after < before:
        return True, "miglioramento lessicografico misurabile"
    if after == before:
        return False, "nessun miglioramento misurabile"
    return False, "regressione al primo livello lessicografico differente"


def objective_definition() -> dict[str, Any]:
    return {
        "comparison": "lexicographic",
        "hard_constraints_separate": True,
        "levels": [
            "integrity",
            "connectivity",
            "geographic_validity",
            "walkability",
            "balance",
            "compactness",
            "aesthetics",
        ],
        "rule": "una regressione a un livello precedente non può essere compensata da livelli successivi",
    }
