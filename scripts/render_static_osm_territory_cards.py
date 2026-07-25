#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from territori.export.static_osm_cards import export_static_osm_card_bundle, read_map_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Genera fronte/retro PNG/JPG statici OSM per ogni territorio")
    parser.add_argument("--run", type=Path, required=True, help="directory della run")
    parser.add_argument(
        "--tile-cache",
        type=Path,
        default=Path(".tile_cache_osm"),
        help="cache dei tile OpenStreetMap",
    )
    parser.add_argument("--jpg", action="store_true", help="genera anche JPG")
    parser.add_argument(
        "--no-backs",
        action="store_true",
        help="non genera i retro con l'elenco degli indirizzi",
    )
    args = parser.parse_args()

    payload = read_map_payload(args.run / "topology_v16.html")
    manifest = export_static_osm_card_bundle(
        payload,
        args.run / "territory_cards_static_png",
        tile_cache_dir=args.tile_cache,
        render_jpg=args.jpg,
        render_backs=not args.no_backs,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
