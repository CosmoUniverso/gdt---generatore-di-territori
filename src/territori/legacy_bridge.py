from __future__ import annotations

import importlib.util
import json
import socket
import shutil
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from territori.config import MunicipalityConfig
from territori.errors import DataQualityError, GenerationError


@dataclass
class PreparedDataset:
    legacy: Any
    config: dict[str, Any]
    data: Any
    corrections: list[Any]
    duplicate_audit: Any
    stats: dict[str, Any]
    warnings: list[str]
    geocode_audit: Any
    xy: Any
    walking_model: Any | None = None


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_legacy_module() -> Any:
    path = Path(__file__).resolve().parent / "runtime/legacy_engine.py"
    specification = importlib.util.spec_from_file_location("territori_v16_legacy", path)
    if specification is None or specification.loader is None:
        raise GenerationError(f"Motore legacy non caricabile: {path}")
    module = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = module
    specification.loader.exec_module(module)
    return module


@contextmanager
def offline_network_guard(enabled: bool) -> Iterator[None]:
    if not enabled:
        yield
        return
    original_connect = socket.socket.connect
    original_create_connection = socket.create_connection

    def deny(*_args: Any, **_kwargs: Any) -> Any:
        raise DataQualityError(
            "Accesso di rete bloccato dalla modalità offline; fornire cache complete o disabilitare --offline"
        )

    socket.socket.connect = deny  # type: ignore[assignment]
    socket.create_connection = deny  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.socket.connect = original_connect  # type: ignore[assignment]
        socket.create_connection = original_create_connection  # type: ignore[assignment]


def write_legacy_config(config: MunicipalityConfig, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(config.legacy_payload)
    snapshot = config.payload.get("paths", {}).get("legacy_config_snapshot")
    if snapshot:
        source = config.resolve_path("legacy_config_snapshot")
        if not source.is_file():
            raise DataQualityError(f"Snapshot configurazione legacy non trovato: {source}")
        # Preserve legacy-only keys, but always overlay the validated V16
        # geography. Copying the snapshot verbatim silently discarded new
        # rules such as forced_address_attachments.
        snapshot_payload = json.loads(source.read_text(encoding="utf-8"))
        snapshot_payload.update(payload)
        payload = snapshot_payload
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination


def prepare_dataset(
    input_path: Path,
    config: MunicipalityConfig,
    *,
    include_walking: bool = False,
    offline: bool = True,
) -> PreparedDataset:
    legacy = load_legacy_module()
    cache = config.resolve_path("geocoding_cache")
    graph = config.resolve_path("graph")
    walking_cache = config.resolve_path("walking_cache")
    required = [input_path.resolve(), cache]
    if include_walking:
        required.extend([graph, walking_cache])
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise DataQualityError(f"File richiesti mancanti: {missing}")
    with tempfile.TemporaryDirectory(prefix="territori-v16-config-") as directory:
        legacy_config_path = write_legacy_config(
            config, Path(directory) / "config_legacy_v13.json"
        )
        legacy_config = legacy.load_config(legacy_config_path)
        try:
            with offline_network_guard(offline):
                data, corrections, duplicate_audit, stats, warnings = legacy.prepare_input(
                    input_path.resolve(),
                    config.payload["input"]["sheet"],
                    legacy_config,
                )
                data, geocode_audit, geocode_warnings = legacy.assign_coordinates(
                    data,
                    legacy_config,
                    legacy.Settings(city=str(config.payload["municipality"]["name"]), country=str(config.payload["municipality"].get("country", "IT"))),
                    cache,
                )
        except DataQualityError:
            raise
        except Exception as error:
            raise DataQualityError(f"Validazione/preparazione input fallita: {error}") from error
        warnings.extend(geocode_warnings)
        xy, _ = legacy.projected_xy(
            data["lat"].to_numpy(float), data["lon"].to_numpy(float)
        )
        data["_x"] = xy[:, 0]
        data["_y"] = xy[:, 1]
        walking_model = None
        if include_walking:
            with offline_network_guard(offline):
                walking_model = legacy.build_walking_model(
                    data,
                    graph,
                    walking_cache,
                    legacy.Settings(city=str(config.payload["municipality"]["name"]), country=str(config.payload["municipality"].get("country", "IT"))),
                    legacy_config_path,
                    refresh=False,
                )
    return PreparedDataset(
        legacy=legacy,
        config=legacy_config,
        data=data,
        corrections=list(corrections),
        duplicate_audit=duplicate_audit,
        stats=dict(stats),
        warnings=list(warnings),
        geocode_audit=geocode_audit,
        xy=xy,
        walking_model=walking_model,
    )
