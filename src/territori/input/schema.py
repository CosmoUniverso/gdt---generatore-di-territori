from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class ColumnRule:
    logical_name: str
    source_name: str
    required: bool
    nullable: bool
    expected_type: str


def column_rules(config_payload: Mapping[str, Any]) -> tuple[ColumnRule, ...]:
    columns = config_payload["input"]["columns"]
    rules = []
    for logical in ("street", "civic", "families", "zone", "latitude", "longitude"):
        source = columns.get(logical)
        if source is None:
            if logical in {"latitude", "longitude"}:
                continue
            raise ValueError(f"Colonna obbligatoria non configurata: {logical}")
        rules.append(
            ColumnRule(
                logical_name=logical,
                source_name=str(source),
                required=logical in {"street", "civic", "families", "zone"},
                nullable=logical in {"latitude", "longitude"},
                expected_type="integer" if logical == "families" else ("number" if logical in {"latitude", "longitude"} else "string"),
            )
        )
    return tuple(rules)


def validate_headers(headers: Iterable[str], rules: Iterable[ColumnRule]) -> list[dict[str, Any]]:
    available = {str(value) for value in headers}
    diagnostics = []
    for rule in rules:
        if rule.required and rule.source_name not in available:
            diagnostics.append(
                {
                    "code": "MISSING_REQUIRED_COLUMN",
                    "column": rule.source_name,
                    "message": f"Colonna obbligatoria assente: {rule.source_name}",
                    "suggested_fix": f"Aggiungere la colonna o aggiornare input.columns.{rule.logical_name}",
                }
            )
    return diagnostics
