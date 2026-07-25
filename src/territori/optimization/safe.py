from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, TypeVar

from territori.optimization.objective import LexicographicObjective, compare_objectives

T = TypeVar("T")


@dataclass(frozen=True)
class SafeChangeResult(Generic[T]):
    accepted: bool
    state: T
    candidate: T
    before: LexicographicObjective
    after: LexicographicObjective
    reason: str
    rollback: bool


def evaluate_safe_change(
    current: T,
    candidate: T,
    scorer: Callable[[T], LexicographicObjective],
    validator: Callable[[T], tuple[bool, str]],
) -> SafeChangeResult[T]:
    """Valuta prima/dopo e restituisce lo stato originale in caso di rifiuto."""

    before = scorer(current)
    valid, validation_reason = validator(candidate)
    after = scorer(candidate)
    if not valid:
        return SafeChangeResult(False, current, candidate, before, after, validation_reason, True)
    accepted, reason = compare_objectives(before, after)
    return SafeChangeResult(
        accepted=accepted,
        state=candidate if accepted else current,
        candidate=candidate,
        before=before,
        after=after,
        reason=reason,
        rollback=not accepted,
    )
