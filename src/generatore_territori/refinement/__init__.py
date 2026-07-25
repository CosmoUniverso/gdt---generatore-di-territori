"""Rifinitura ricorsiva verificata delle assegnazioni territoriali."""

from .recursive import (
    RecursiveRefinementResult,
    RefinerConfig,
    RefinementAuditEntry,
    RefinementProposal,
    assignment_fingerprint,
    build_natural_blocks,
    refine_assignment,
)

__all__ = [
    "RecursiveRefinementResult",
    "RefinerConfig",
    "RefinementAuditEntry",
    "RefinementProposal",
    "assignment_fingerprint",
    "build_natural_blocks",
    "refine_assignment",
]
