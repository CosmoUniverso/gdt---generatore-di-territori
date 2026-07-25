from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from shapely.geometry import Polygon, mapping
from shapely.ops import unary_union

from territori.config import MunicipalityConfig
from territori.utils import canonical_json_bytes, sha256_file

_PAYLOAD_PATTERN = re.compile(r"const payload=(\{.*?\});\s*const map=", re.DOTALL)


def read_map_payload(path: Path) -> dict[str, Any]:
    document = path.read_text(encoding="utf-8")
    match = _PAYLOAD_PATTERN.search(document)
    if not match:
        raise ValueError(f"Payload JSON non trovato nella mappa: {path}")
    return json.loads(match.group(1))


def _feature(geometry: dict[str, Any] | None, properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "Feature", "geometry": geometry, "properties": properties}


def _collection(features: list[dict[str, Any]], **metadata: Any) -> dict[str, Any]:
    return {"type": "FeatureCollection", "features": features, "metadata": metadata}


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(payload))


def export_geojson_bundle(
    map_path: Path,
    report: dict[str, Any],
    config: MunicipalityConfig,
    destination: Path,
) -> dict[str, dict[str, Any]]:
    payload = read_map_payload(map_path)
    points_by_row = {int(item["row"]): item for item in payload.get("points", [])}
    common = {
        "generator_version": "16.0.0rc1",
        "source_map_sha256": sha256_file(map_path),
        "municipality": config.payload["municipality"],
    }

    units = []
    for item in sorted(points_by_row.values(), key=lambda value: int(value["row"])):
        props = {key: value for key, value in item.items() if key not in {"lat", "lon"}}
        props["feature_type"] = "unit"
        units.append(
            _feature(
                {"type": "Point", "coordinates": [float(item["lon"]), float(item["lat"])]},
                props,
            )
        )

    cells = []
    territory_polygons: dict[int, list[Polygon]] = defaultdict(list)
    for area in sorted(payload.get("areas", []), key=lambda value: int(value["row"])):
        coordinates = [(float(lon), float(lat)) for lat, lon in area["polygon"]]
        if coordinates and coordinates[0] != coordinates[-1]:
            coordinates.append(coordinates[0])
        polygon = Polygon(coordinates)
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        territory = int(area["territory"])
        territory_polygons[territory].append(polygon)
        cells.append(
            _feature(
                mapping(polygon),
                {
                    "feature_type": "territory_cell",
                    "territory": territory,
                    "row": int(area["row"]),
                    "color": area.get("color"),
                },
            )
        )

    totals = {int(key): value for key, value in payload.get("territoryTotals", {}).items()}
    special = {int(value) for value in payload.get("specialGroups", [])}
    territories = []
    boundaries = []
    for territory in sorted(territory_polygons):
        geometry = unary_union(territory_polygons[territory])
        props = {
            "feature_type": "territory",
            "territory": territory,
            "families": totals.get(territory),
            "special": territory in special,
        }
        territories.append(_feature(mapping(geometry), props))
        boundaries.append(
            _feature(
                mapping(geometry.boundary),
                {**props, "feature_type": "territory_boundary"},
            )
        )

    anomalies = []
    for anomaly in sorted(payload.get("anomalies", []), key=lambda value: int(value["index"])):
        coords = [[float(lon), float(lat)] for lat, lon in anomaly.get("points", [])]
        geometry: dict[str, Any] | None
        if len(coords) == 1:
            geometry = {"type": "Point", "coordinates": coords[0]}
        elif coords:
            geometry = {"type": "MultiPoint", "coordinates": coords}
        else:
            geometry = None
        props = {key: value for key, value in anomaly.items() if key != "points"}
        props["feature_type"] = "anomaly"
        anomalies.append(_feature(geometry, props))

    barriers = []
    for barrier in config.payload["geography"].get("barriers", []):
        geometry = barrier.get("geometry")
        properties = {key: value for key, value in barrier.items() if key != "geometry"}
        properties["feature_type"] = "barrier"
        barriers.append(_feature(geometry, properties))

    proposals = []
    for audit_index, entry in enumerate(report.get("audit", [])):
        changes = entry.get("details", {}).get("changes", [])
        for change in changes:
            row = int(change["row"])
            point = points_by_row.get(row)
            geometry = None
            if point:
                geometry = {
                    "type": "Point",
                    "coordinates": [float(point["lon"]), float(point["lat"])],
                }
            proposals.append(
                _feature(
                    geometry,
                    {
                        "feature_type": "proposal",
                        "audit_index": audit_index,
                        "proposal_id": entry.get("proposal_id"),
                        "kind": entry.get("kind"),
                        "outcome": entry.get("outcome"),
                        "rollback": bool(entry.get("rollback", False)),
                        "reason": entry.get("reason"),
                        **change,
                    },
                )
            )

    metadata_feature = _feature(
        None,
        {
            "feature_type": "metadata",
            **common,
            "error_vector": report.get("final_topology", {}).get("error_vector", {}),
            "quality_assessment": report.get("quality_assessment", {}),
        },
    )
    outputs = {
        "units": _collection(units, **common),
        "territory_cells": _collection(cells, **common),
        "territories": _collection(territories, **common),
        "boundaries": _collection(boundaries, **common),
        "anomalies": _collection(anomalies, **common),
        "barriers": _collection(barriers, **common),
        "proposals": _collection(proposals, **common),
        "metadata": _collection([metadata_feature], **common),
    }
    manifest: dict[str, dict[str, Any]] = {}
    for name, content in outputs.items():
        path = destination / f"{name}.geojson"
        _write(path, content)
        manifest[name] = {
            "path": str(path.relative_to(destination.parent)),
            "sha256": sha256_file(path),
            "features": len(content["features"]),
        }
    return manifest
