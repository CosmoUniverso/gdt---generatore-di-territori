from __future__ import annotations

import json
from pathlib import Path

from territori.config.loader import MunicipalityConfig
from territori.legacy_bridge import write_legacy_config


def test_snapshot_is_overlaid_with_validated_v16_geography(tmp_path: Path) -> None:
    snapshot = tmp_path / "legacy.json"
    snapshot.write_text(json.dumps({"name": "legacy", "special_territories": []}), encoding="utf-8")
    config_path = tmp_path / "config.json"
    config_path.write_text("{}", encoding="utf-8")
    payload = {
        "municipality": {"id": "test", "name": "Test"},
        "paths": {"legacy_config_snapshot": "legacy.json"},
        "geography": {
            "service_bbox": {"min_lat": 0, "max_lat": 1, "min_lon": 0, "max_lon": 1},
            "forced_address_attachments": [
                {
                    "addresses": ["Via Alfa 1"],
                    "strategy": "nearest_territory",
                }
            ],
        },
    }
    config = MunicipalityConfig(config_path, payload)
    destination = tmp_path / "output.json"

    write_legacy_config(config, destination)
    written = json.loads(destination.read_text(encoding="utf-8"))

    assert written["name"] == "Test"
    assert written["forced_address_attachments"][0]["addresses"] == ["Via Alfa 1"]
