from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping


BORDER_KINDS = {
    "severe_island": "fragmento isolato o civico circondato",
    "street_alternation": "alternanza anomala lungo la stessa via",
    "street_fragmentation": "rientro multiplo lungo la stessa via",
    "hole": "enclave o buco",
    "peninsula": "corridoio o appendice fragile",
    "topological_interlock": "intreccio topologico",
    "nucleus_barrier_violation": "barriera o blocco indivisibile violato",
}


def summarize_border_anomalies(anomalies: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    selected = [item for item in anomalies if item.get("kind") in BORDER_KINDS]
    counts = Counter(str(item.get("kind")) for item in selected)
    return {
        "total": len(selected),
        "counts": dict(sorted(counts.items())),
        "categories": BORDER_KINDS,
        "critical": [
            dict(item)
            for item in selected
            if float(item.get("severity", 0.0)) >= 1.0
            and item.get("status") not in {"accepted_exception", "data_quality_blocked"}
        ],
    }
