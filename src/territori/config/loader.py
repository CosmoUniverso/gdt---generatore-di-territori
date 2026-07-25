from __future__ import annotations

import json
from importlib.resources import files
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

from territori.errors import ConfigurationError
from territori.utils import sha256_file


@dataclass(frozen=True)
class MunicipalityConfig:
    path: Path
    payload: dict[str, Any]

    @property
    def base_dir(self) -> Path:
        return self.path.parent

    def resolve_path(self, key: str) -> Path:
        raw = Path(self.payload["paths"][key])
        return raw if raw.is_absolute() else (self.base_dir / raw).resolve()

    @property
    def municipality_id(self) -> str:
        return str(self.payload["municipality"]["id"])

    @property
    def legacy_payload(self) -> dict[str, Any]:
        geo = self.payload["geography"]
        return {
            "name": self.payload["municipality"]["name"],
            "service_bbox": geo["service_bbox"],
            "street_aliases": geo.get("street_aliases", {}),
            "manual_coordinates": geo.get("manual_coordinates", {}),
            "locked_zones": geo.get("locked_zones", []),
            "component_merges": geo.get("component_merges", []),
            "borrow_rules": geo.get("borrow_rules", []),
            "satellite_donor_preferences": geo.get("satellite_donor_preferences", {}),
            "special_territories": geo.get("special_territories", []),
            "forced_address_attachments": geo.get("forced_address_attachments", []),
        }

    def fingerprint(self) -> str:
        return sha256_file(self.path)


def _schema_path() -> Path:
    packaged = files("territori.schemas").joinpath("municipality-config-v2.schema.json")
    candidate = Path(str(packaged))
    if candidate.is_file():
        return candidate
    project = Path(__file__).resolve().parents[3]
    fallback = project / "schemas/municipality-config-v2.schema.json"
    if fallback.is_file():
        return fallback
    raise ConfigurationError(f"Schema di configurazione non trovato: {candidate}")


def load_config(path: Path, schema_path: Path | None = None) -> MunicipalityConfig:
    path = path.resolve()
    if not path.is_file():
        raise ConfigurationError(f"Configurazione non trovata: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ConfigurationError(
            f"JSON non valido in {path}:{error.lineno}:{error.colno}: {error.msg}"
        ) from error
    schema = json.loads((schema_path or _schema_path()).read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    errors = sorted(validator.iter_errors(payload), key=lambda item: list(item.absolute_path))
    if errors:
        details = []
        for error in errors[:20]:
            location = ".".join(str(part) for part in error.absolute_path) or "<root>"
            details.append(f"{location}: {error.message}")
        raise ConfigurationError("Configurazione incompatibile:\n- " + "\n- ".join(details))
    targets = payload["targets"]
    if not (
        targets["accepted_min"] <= targets["ideal_min"]
        <= targets["families"]
        <= targets["ideal_max"] <= targets["accepted_max"]
    ):
        raise ConfigurationError(
            "Ordine soglie non valido: accepted_min <= ideal_min <= target <= ideal_max <= accepted_max"
        )
    bbox = payload["geography"]["service_bbox"]
    if bbox["min_lat"] >= bbox["max_lat"] or bbox["min_lon"] >= bbox["max_lon"]:
        raise ConfigurationError("Bounding box non valida: min deve essere inferiore a max")
    return MunicipalityConfig(path=path, payload=payload)
