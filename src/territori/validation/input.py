from __future__ import annotations

from pathlib import Path
from typing import Any

from territori.config import MunicipalityConfig
from territori.domain import Diagnostic
from territori.legacy_bridge import PreparedDataset, prepare_dataset


def validate_input(
    input_path: Path,
    config: MunicipalityConfig,
    *,
    offline: bool = True,
    include_walking: bool = False,
) -> tuple[PreparedDataset, list[Diagnostic]]:
    prepared = prepare_dataset(
        input_path,
        config,
        include_walking=include_walking,
        offline=offline,
    )
    diagnostics: list[Diagnostic] = []
    stats = prepared.stats
    if stats.get("invalid_rows", 0):
        diagnostics.append(
            Diagnostic(
                code="INPUT_INVALID_ROWS",
                severity="warning",
                message=f"{stats['invalid_rows']} righe escluse dal motore legacy",
                suggested_fix="Controllare il foglio Correzioni input e le righe senza via/civico/famiglie valide.",
            )
        )
    if stats.get("cross_zone_duplicate_addresses", 0):
        diagnostics.append(
            Diagnostic(
                code="CROSS_ZONE_DUPLICATES",
                severity="info",
                message=(
                    f"{stats['cross_zone_duplicate_addresses']} indirizzi compaiono in più zone; "
                    "sono conservati e auditati"
                ),
            )
        )
    if int(prepared.data["N. famiglie"].sum()) != int(stats["families_valid"]):
        diagnostics.append(
            Diagnostic(
                code="FAMILY_RECONCILIATION_FAILED",
                severity="critical",
                message="La somma delle famiglie preparate non coincide con families_valid",
            )
        )
    if prepared.data.index.duplicated().any():
        diagnostics.append(
            Diagnostic(
                code="DUPLICATE_INTERNAL_ROW_IDS",
                severity="critical",
                message="Identificatori interni duplicati dopo la preparazione",
            )
        )
    return prepared, diagnostics


def validation_payload(
    prepared: PreparedDataset,
    diagnostics: list[Diagnostic],
) -> dict[str, Any]:
    return {
        "valid": not any(item.severity == "critical" for item in diagnostics),
        "stats": prepared.stats,
        "warnings": prepared.warnings,
        "diagnostics": [item.to_dict() for item in diagnostics],
    }
