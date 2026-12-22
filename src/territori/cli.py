from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

from territori import __version__
from territori.campaign import export_campaign_workbook
from territori.config import load_config
from territori.domain import OperationMode
from territori.errors import TerritoriError
from territori.export import export_geojson_bundle, export_static_osm_card_bundle, read_map_payload
from territori.pipeline import compare_reports, run_generation
from territori.utils import canonical_json_bytes, sha256_file
from territori.validation import assess_coordinates, coordinate_quality_summary, validate_input, validation_payload


def _json_print(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="territori", description="Generatore di Territori V16")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="valida censimento, config, coordinate e cache")
    validate.add_argument("--input", required=True, type=Path)
    validate.add_argument("--config", required=True, type=Path)
    validate.add_argument("--offline", action=argparse.BooleanOptionalAction, default=True)
    validate.add_argument("--json", action="store_true")

    generate = sub.add_parser("generate", help="genera una run atomica e verificabile")
    generate.add_argument("--input", required=True, type=Path)
    generate.add_argument("--config", required=True, type=Path)
    generate.add_argument("--run-dir", required=True, type=Path)
    generate.add_argument("--mode", choices=[item.value for item in OperationMode])
    generate.add_argument("--seed", type=int)
    generate.add_argument("--offline", action=argparse.BooleanOptionalAction, default=True)
    generate.add_argument("--verify-determinism", action=argparse.BooleanOptionalAction, default=True)
    generate.add_argument("--tests-summary", type=Path)
    generate.add_argument("--dry-run", action="store_true")
    generate.add_argument("--resume", action="store_true")
    generate.add_argument("--json", action="store_true")
    generate.add_argument("--cards-static-png", action=argparse.BooleanOptionalAction, default=True, help="genera PNG statici per territorio nella run")
    generate.add_argument("--cards-jpg", action=argparse.BooleanOptionalAction, default=False, help="genera anche JPG statici per territorio")
    generate.add_argument("--cards-backs", action=argparse.BooleanOptionalAction, default=True, help="genera i retro con elenco indirizzi")
    generate.add_argument("--tile-cache", type=Path, help="directory cache per i tile OpenStreetMap")

    campaign = sub.add_parser(
        "campaign-export",
        help="crea un censimento campagna ricomponendo gli indirizzi marcati indivisibili",
    )
    campaign.add_argument("--input", required=True, type=Path)
    campaign.add_argument("--output", required=True, type=Path)
    campaign.add_argument("--sheet", default="Master indirizzi")
    campaign.add_argument("--json", action="store_true")

    review = sub.add_parser("review", help="mostra la coda di revisione di una run")
    review.add_argument("--run", required=True, type=Path)
    review.add_argument("--json", action="store_true")

    compare = sub.add_parser("compare", help="confronta due report JSON")
    compare.add_argument("--baseline", required=True, type=Path)
    compare.add_argument("--candidate", required=True, type=Path)
    compare.add_argument("--output", type=Path)

    export = sub.add_parser("export", help="rigenera GeoJSON e mappe per territorio da una run")
    export.add_argument("--run", required=True, type=Path)
    export.add_argument("--config", required=True, type=Path)
    export.add_argument("--cards-static-png", action=argparse.BooleanOptionalAction, default=False, help="genera PNG statici per territorio")
    export.add_argument("--cards-jpg", action=argparse.BooleanOptionalAction, default=False, help="genera anche JPG statici per territorio")
    export.add_argument("--cards-backs", action=argparse.BooleanOptionalAction, default=True, help="genera i retro con elenco indirizzi")
    export.add_argument("--tile-cache", type=Path, help="directory cache per i tile OpenStreetMap")

    doctor = sub.add_parser("doctor", help="controlla ambiente e percorsi")
    doctor.add_argument("--config", required=True, type=Path)
    doctor.add_argument("--json", action="store_true")
    return parser


def _cmd_validate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    prepared, diagnostics = validate_input(args.input, config, offline=args.offline, include_walking=True)
    assessments = assess_coordinates(prepared, config)
    payload = validation_payload(prepared, diagnostics)
    payload["coordinate_quality"] = coordinate_quality_summary(assessments)
    payload["config_sha256"] = config.fingerprint()
    if args.json:
        _json_print(payload)
    else:
        print(f"valid={payload['valid']} rows={prepared.stats['rows_after_merge']} families={prepared.stats['families_valid']}")
        print(json.dumps(payload["coordinate_quality"], ensure_ascii=False, sort_keys=True))
    return 0 if payload["valid"] else 4


def _cmd_generate(args: argparse.Namespace, raw_argv: list[str]) -> int:
    config = load_config(args.config)
    if args.seed is not None:
        config.payload["engine"]["seed"] = int(args.seed)
    mode = OperationMode(args.mode or config.payload["engine"]["default_mode"])
    if args.resume and (args.run_dir / "run_manifest.json").is_file():
        manifest = json.loads((args.run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        _json_print({"resumed": True, "manifest": manifest})
        return 0
    if args.dry_run:
        prepared, diagnostics = validate_input(args.input, config, offline=args.offline, include_walking=True)
        payload = validation_payload(prepared, diagnostics)
        payload["dry_run"] = True
        _json_print(payload)
        return 0 if payload["valid"] else 4
    result = run_generation(
        input_path=args.input.resolve(),
        config=config,
        run_dir=args.run_dir.resolve(),
        mode=mode,
        offline=args.offline,
        verify_determinism=args.verify_determinism,
        tests_summary_path=args.tests_summary,
        command=["territori", *raw_argv],
        cards_static_png=args.cards_static_png,
        cards_jpg=args.cards_jpg,
        cards_backs=args.cards_backs,
        tile_cache_dir=args.tile_cache,
    )
    if args.json:
        _json_print({key: value for key, value in result.items() if key != "report"})
    else:
        print(f"status={result['status']} publishable={result['publishable']} run={result['run_dir']}")
    return 0 if result["status"] not in {"FAILED", "NEEDS_DATA_FIX"} else 7


def _cmd_campaign_export(args: argparse.Namespace) -> int:
    stats = export_campaign_workbook(
        args.input.resolve(),
        args.output.resolve(),
        sheet_name=args.sheet,
    )
    payload = {"output": str(args.output.resolve()), **stats}
    if args.json:
        _json_print(payload)
    else:
        print(
            f"campaign_groups={stats['campaign_groups']} "
            f"rows={stats['rows_campaign']} families={stats['families_campaign']} "
            f"output={args.output.resolve()}"
        )
    return 0


def _cmd_review(args: argparse.Namespace) -> int:
    path = args.run / "review_queue.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if args.json:
        _json_print(payload)
    else:
        for index, item in enumerate(payload.get("items", []), 1):
            label = item.get("address") or ", ".join(item.get("addresses", []))
            print(f"{index}. {item.get('severity')} · {item.get('problem')} · {label}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    payload = compare_reports(baseline, candidate)
    if args.output:
        args.output.write_bytes(canonical_json_bytes(payload))
    _json_print(payload)
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    report_path = args.run / "report_v16.json"
    map_path = args.run / "topology_v16.html"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    payload: dict[str, Any] = {}
    payload["geojson"] = export_geojson_bundle(map_path, report, config, args.run / "geojson")
    if args.cards_static_png or args.cards_jpg:
        tile_cache_dir = (args.tile_cache or (args.run / ".tile_cache_osm")).resolve()
        map_payload = read_map_payload(map_path)
        payload["territory_cards_static_png"] = export_static_osm_card_bundle(
            map_payload,
            args.run / "territory_cards_static_png",
            tile_cache_dir=tile_cache_dir,
            render_jpg=args.cards_jpg,
            render_backs=args.cards_backs,
            workbook_path=args.run / "Territori_v16.xlsx",
            congregation_name=str(config.payload["municipality"].get("name", "")),
        )
    _json_print(payload)
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    checks = []
    for key in config.payload["paths"]:
        path = config.resolve_path(key)
        checks.append({"name": key, "path": str(path), "exists": path.is_file(), "sha256": sha256_file(path) if path.is_file() else None})
    checks.extend(
        [
            {"name": "python", "value": sys.version, "ok": sys.version_info >= (3, 11)},
            {"name": "disk_free_bytes", "value": shutil.disk_usage(args.config.parent).free, "ok": shutil.disk_usage(args.config.parent).free > 500_000_000},
        ]
    )
    payload = {"ok": all(item.get("exists", item.get("ok", True)) for item in checks), "checks": checks}
    if args.json:
        _json_print(payload)
    else:
        for item in checks:
            print(json.dumps(item, ensure_ascii=False, sort_keys=True))
    return 0 if payload["ok"] else 3


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = _parser()
    args = parser.parse_args(raw)
    try:
        if args.command == "validate":
            return _cmd_validate(args)
        if args.command == "generate":
            return _cmd_generate(args, raw)
        if args.command == "campaign-export":
            return _cmd_campaign_export(args)
        if args.command == "review":
            return _cmd_review(args)
        if args.command == "compare":
            return _cmd_compare(args)
        if args.command == "export":
            return _cmd_export(args)
        if args.command == "doctor":
            return _cmd_doctor(args)
        parser.error("comando non gestito")
    except TerritoriError as error:
        print(f"ERRORE[{error.exit_code}]: {error}", file=sys.stderr)
        return error.exit_code
    return 2
