from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from territori.optimization.objective import HardConstraintState


@dataclass(frozen=True)
class AssignmentAudit:
    hard: HardConstraintState
    total_families: int
    assigned_families: int
    unit_count: int
    assigned_unit_count: int


def audit_assignment(
    assignment: Sequence[int] | np.ndarray,
    families: Sequence[int] | np.ndarray,
    *,
    expected_families: int | None = None,
    expected_units: int | None = None,
    indivisible_blocks: Iterable[Iterable[int]] = (),
) -> AssignmentAudit:
    values = np.asarray(assignment, dtype=np.int64)
    weights = np.asarray(families, dtype=np.int64)
    if values.ndim != 1 or weights.ndim != 1 or values.shape != weights.shape:
        raise ValueError("assignment e families devono essere vettori allineati")
    valid_mask = values >= 0
    assigned_families = int(weights[valid_mask].sum())
    total_families = int(weights.sum()) if expected_families is None else int(expected_families)
    unit_count = len(values) if expected_units is None else int(expected_units)
    assigned_units = int(valid_mask.sum())
    split_blocks = 0
    for block in indivisible_blocks:
        rows = sorted({int(row) for row in block})
        if not rows:
            continue
        if min(rows) < 0 or max(rows) >= len(values):
            raise ValueError("blocco indivisibile fuori intervallo")
        if len({int(values[row]) for row in rows}) > 1:
            split_blocks += 1
    lost = max(0, total_families - assigned_families)
    duplicated = max(0, assigned_families - total_families)
    return AssignmentAudit(
        hard=HardConstraintState(
            lost_families=lost,
            duplicated_families=duplicated,
            unassigned_units=max(0, unit_count - assigned_units),
            multiply_assigned_units=0,
            split_indivisible_blocks=split_blocks,
        ),
        total_families=total_families,
        assigned_families=assigned_families,
        unit_count=unit_count,
        assigned_unit_count=assigned_units,
    )
