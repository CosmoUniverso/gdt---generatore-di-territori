from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping


def group_review_cases(items: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Raggruppa anomalie della stessa decisione senza nascondere le righe coinvolte."""

    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for item in items:
        key = (
            str(item.get("rule_id") or item.get("problem") or item.get("kind") or "unknown"),
            str(item.get("status") or ""),
            str(item.get("street") or ""),
        )
        groups[key].append(item)
    output = []
    for (case_id, status, street), members in sorted(groups.items()):
        rows = sorted({int(row) for item in members for row in item.get("row_ids", [])})
        addresses = sorted({str(value) for item in members for value in item.get("addresses", [])})
        output.append(
            {
                "case_id": case_id,
                "status": status,
                "street": street,
                "anomaly_count": len(members),
                "row_ids": rows,
                "addresses": addresses,
                "reasons": sorted({str(item.get("reason") or item.get("cause") or "") for item in members}),
            }
        )
    return output
