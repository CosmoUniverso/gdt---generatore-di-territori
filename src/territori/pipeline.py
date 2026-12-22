from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from territori.config import MunicipalityConfig
from territori.domain import CoordinateStatus, OperationMode, RunStatus
from territori.errors import DataQualityError, GenerationError
from territori.diagnostics.borders import summarize_border_anomalies
from territori.optimization.objective import objective_definition
from territori.review.queue import group_review_cases
from territori.export import export_geojson_bundle, export_static_osm_card_bundle, read_map_payload
from territori.legacy_bridge import prepare_dataset, project_root, write_legacy_config
from territori.reporting import (
    build_manifest,
    render_markdown_report,
    write_manifest,
    write_markdown_report,
)
from territori.utils import atomic_directory, canonical_json_bytes, sha256_file
from territori.validation import assess_coordinates, coordinate_quality_summary, validate_input
from territori.validation.gates import evaluate_publication


def _link_or_copy(source: Path, destination: Path) -> None:
    """Isola gli input di run: hardlink quando possibile, copia come fallback."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    try:
        os.link(source.resolve(), destination)
    except OSError:
        shutil.copy2(source, destination)


def _legacy_data_dir(input_path: Path, config: MunicipalityConfig, root: Path) -> Path:
    data_dir = root / "legacy_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    mapping = {
        "Censimento_corretto_v13.xlsx": input_path.resolve(),
        "rete_pedonale_legacy_v13.graphml": config.resolve_path("graph"),
        "geocodifica_cache_v13.sqlite": config.resolve_path("geocoding_cache"),
        "distanze_pedonali_v13.npz": config.resolve_path("walking_cache"),
    }
    for name, source in mapping.items():
        if not source.is_file():
            raise DataQualityError(f"File richiesto non trovato: {source}")
        _link_or_copy(source, data_dir / name)
    write_legacy_config(config, data_dir / "config_legacy_v13.json")
    return data_dir


def _offline_sitecustomize(root: Path) -> Path:
    directory = root / "offline_guard"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "sitecustomize.py").write_text(
        """
import os, socket
if os.environ.get('TERRITORI_BLOCK_NETWORK') == '1':
    def _deny(*args, **kwargs):
        raise RuntimeError('Accesso di rete bloccato da Generatore di Territori V16')
    socket.socket.connect = _deny
    socket.create_connection = _deny
""".lstrip(),
        encoding="utf-8",
    )
    return directory


def _run_command(command: list[str], *, cwd: Path, log_path: Path, offline: bool, guard: Path) -> None:
    env = os.environ.copy()
    pythonpath = [str(guard), str(cwd / "src")]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    if offline:
        env["TERRITORI_BLOCK_NETWORK"] = "1"
    # Evita oversubscription e deadlock di inizializzazione BLAS tra run consecutive.
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[key] = "1"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_stream:
        result = subprocess.run(
            command,
            env=env,
            text=True,
            stdout=log_stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode != 0:
        raise GenerationError(
            f"Comando fallito con codice {result.returncode}: {' '.join(command)}\n"
            f"Log: {log_path}"
        )


def _output_paths(root: Path) -> dict[str, Path]:
    return {
        "excel": root / "Territori_v16.xlsx",
        "map": root / "topology_v16.html",
        "report": root / "report_v16.json",
        "runtime": root / "runtime_v16.txt",
        "command_log": root / "command.log",
    }


def _single_generation(
    *,
    input_path: Path,
    config: MunicipalityConfig,
    mode: OperationMode,
    root: Path,
    protected_rows_path: Path,
    offline: bool,
) -> dict[str, Path]:
    project = project_root()
    data_dir = _legacy_data_dir(input_path, config, root)
    guard = _offline_sitecustomize(root)
    outputs = _output_paths(root)
    baseline_xlsx = config.resolve_path("baseline_territories")
    comparison_xlsx = config.resolve_path("comparison_territories")
    quality_baseline = config.resolve_path("quality_baseline_report")
    residual_decisions = config.resolve_path("residual_decisions")
    baseline_history = config.resolve_path("baseline_refinement_report")
    required = [
        baseline_xlsx,
        comparison_xlsx,
        quality_baseline,
        residual_decisions,
        baseline_history,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise DataQualityError(f"Artefatti baseline mancanti: {missing}")

    iterations = int(config.payload["engine"]["max_iterations"])
    if mode is OperationMode.EXPLORATORY:
        iterations *= int(config.payload["engine"].get("exploratory_multiplier", 3))

    final_input = baseline_xlsx
    history_reports = [baseline_history]
    if iterations > 0:
        staging = root / "staging"
        staging.mkdir(parents=True, exist_ok=True)
        refine_command = [
            sys.executable,
            "-m",
            "territori.runtime.refine_topology",
            "--data-dir",
            str(data_dir),
            "--territories-xlsx",
            str(baseline_xlsx),
            "--output-excel",
            str(staging / "candidate.xlsx"),
            "--output-map",
            str(staging / "candidate.html"),
            "--output-report",
            str(staging / "candidate.json"),
            "--output-log",
            str(staging / "candidate_runtime.txt"),
            "--max-iterations",
            str(iterations),
            "--time-limit",
            "0",
            "--protected-rows",
            str(protected_rows_path),
            "--strict",
        ]
        if mode is OperationMode.STRICT:
            refine_command.append("--no-automatic-special")
        _run_command(
            refine_command,
            cwd=project,
            log_path=staging / "refine_command.log",
            offline=offline,
            guard=guard,
        )
        final_input = staging / "candidate.xlsx"
        history_reports.append(staging / "candidate.json")

    final_command = [
        sys.executable,
        "-m",
        "territori.runtime.refine_topology",
        "--data-dir",
        str(data_dir),
        "--territories-xlsx",
        str(final_input),
        "--output-excel",
        str(outputs["excel"]),
        "--output-map",
        str(outputs["map"]),
        "--output-report",
        str(outputs["report"]),
        "--output-log",
        str(outputs["runtime"]),
        "--quality-baseline-report",
        str(quality_baseline),
        "--residual-decisions",
        str(residual_decisions),
        "--comparison-xlsx",
        str(comparison_xlsx),
        "--export-only",
        "--strict",
    ]
    for history in history_reports:
        final_command.extend(["--history-report", str(history)])
    _run_command(
        final_command,
        cwd=project,
        log_path=outputs["command_log"],
        offline=offline,
        guard=guard,
    )
    return outputs


def _xlsx_basic_valid(path: Path) -> tuple[bool, list[str]]:
    errors: list[str] = []
    try:
        with zipfile.ZipFile(path) as archive:
            broken = archive.testzip()
            if broken:
                errors.append(f"Entry ZIP corrotta: {broken}")
            markers = (b"#REF!", b"#DIV/0!", b"#VALUE!", b"#NAME?", b"#N/A")
            for name in archive.namelist():
                if name.startswith("xl/worksheets/") and name.endswith(".xml"):
                    data = archive.read(name)
                    for marker in markers:
                        if marker in data:
                            errors.append(f"{marker.decode()} in {name}")
    except Exception as error:
        errors.append(str(error))
    return not errors, errors


def _load_tests_summary(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {"passed": False, "reason": "evidenza test non fornita"}
    payload = json.loads(path.resolve().read_text(encoding="utf-8"))
    return payload


def _review_and_autonomy(
    report: dict[str, Any],
    assessments: list[Any],
    prepared: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    raw_review: list[dict[str, Any]] = []
    review_rows: set[int] = set()
    quality_items = [
        item
        for item in report.get("quality_assessment", {}).get("items", [])
        if item.get("status") in {"actionable", "data_quality_blocked", "accepted_exception"}
    ]
    quality_rows = {int(row) for item in quality_items for row in item.get("row_ids", [])}
    for item in assessments:
        if item.human_approval_required and item.row not in quality_rows:
            payload = item.to_dict()
            payload["problem"] = "coordinate_quality"
            payload["case_id"] = f"coordinate-row-{item.row}"
            payload["severity"] = (
                "critical"
                if item.status in {CoordinateStatus.INVALID, CoordinateStatus.MISSING}
                else "high"
            )
            raw_review.append(payload)
            review_rows.add(item.row)
    for item in quality_items:
        raw_review.append(
            {
                "case_id": item.get("rule_id") or f"{item.get('kind')}-{'-'.join(str(row) for row in item.get('row_ids', []))}",
                "problem": item.get("kind"),
                "kind": item.get("kind"),
                "rule_id": item.get("rule_id"),
                "street": item.get("street", ""),
                "severity": "high" if item.get("status") != "accepted_exception" else "medium",
                "status": item.get("status"),
                "cause": item.get("reason"),
                "reason": item.get("reason"),
                "row_ids": item.get("row_ids", []),
                "addresses": item.get("addresses", []),
                "territories": item.get("territory_numbers", []),
                "data_missing": (
                    "coordinata verificata" if item.get("status") == "data_quality_blocked" else ""
                ),
                "attempts": item.get("evidence", []),
                "alternatives": [],
                "minimum_human_intervention": (
                    "approvare/correggere il dato" if item.get("status") == "data_quality_blocked" else "revisione visiva"
                ),
            }
        )
        review_rows.update(int(row) for row in item.get("row_ids", []))
    cases = group_review_cases(raw_review)
    weights = prepared.data["N. famiglie"].to_numpy(int)
    reviewed_families = int(weights[list(sorted(review_rows))].sum()) if review_rows else 0
    total_families = int(weights.sum())
    total_units = len(weights)
    quality = report.get("quality_assessment", {})
    autonomy = {
        "unit_percent": round(100.0 * (total_units - len(review_rows)) / total_units, 3),
        "family_percent": round(100.0 * (total_families - reviewed_families) / total_families, 3),
        "anomalies_resolved_automatically_percent": round(
            100.0 * float(quality.get("resolved_units", 0)) / max(1, int(quality.get("baseline_priority_units", 0))),
            3,
        ),
        "weighted_by_severity_percent": float(quality.get("reviewed_coverage_percent", 0.0)),
        "review_cases": len(cases),
        "review_rows": len(review_rows),
        "review_families": reviewed_families,
        "definition": {
            "unit_percent": "unità non appartenenti a nessun caso di revisione",
            "family_percent": "famiglie non appartenenti a nessun caso di revisione",
            "weighted_by_severity_percent": "copertura V15 delle anomalie prioritarie, senza ridefinizione",
        },
    }
    return cases, raw_review, autonomy


def _write_review_files(
    root: Path,
    review: list[dict[str, Any]],
    raw_review: list[dict[str, Any]],
) -> None:
    (root / "review_queue.json").write_bytes(
        canonical_json_bytes({"items": review, "raw_items": raw_review})
    )
    fields = [
        "case_id",
        "problem",
        "anomaly_count",
        "severity",
        "status",
        "address",
        "addresses",
        "row",
        "row_ids",
        "territory",
        "territories",
        "cause",
        "reasons",
        "recommended_action",
        "minimum_human_intervention",
    ]
    with (root / "review_queue.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for item in review:
            row = dict(item)
            for key in ("addresses", "row_ids", "territories", "reasons"):
                if isinstance(row.get(key), (list, tuple)):
                    row[key] = " | ".join(str(value) for value in row[key])
            writer.writerow(row)


def compare_reports(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    before = baseline.get("final_topology", baseline.get("initial_topology", {})).get("error_vector", {})
    after = candidate.get("final_topology", {}).get("error_vector", {})
    metrics = sorted(set(before) | set(after))
    return {
        "metrics": {
            metric: {
                "baseline": before.get(metric),
                "candidate": after.get(metric),
                "delta": (
                    None
                    if not isinstance(before.get(metric), (int, float)) or not isinstance(after.get(metric), (int, float))
                    else round(float(after[metric]) - float(before[metric]), 6)
                ),
            }
            for metric in metrics
        },
        "dataset": {
            "families_baseline": baseline.get("dataset", {}).get("families_assigned"),
            "families_candidate": candidate.get("dataset", {}).get("families_assigned"),
            "units_baseline": baseline.get("dataset", {}).get("rows_assigned"),
            "units_candidate": candidate.get("dataset", {}).get("rows_assigned"),
        },
        "quality": {
            "raw_reduction_baseline": baseline.get("quality_assessment", {}).get("raw_reduction_percent"),
            "raw_reduction_candidate": candidate.get("quality_assessment", {}).get("raw_reduction_percent"),
            "reviewed_coverage_baseline": baseline.get("quality_assessment", {}).get("reviewed_coverage_percent"),
            "reviewed_coverage_candidate": candidate.get("quality_assessment", {}).get("reviewed_coverage_percent"),
        },
    }


def run_generation(
    *,
    input_path: Path,
    config: MunicipalityConfig,
    run_dir: Path,
    mode: OperationMode,
    offline: bool,
    verify_determinism: bool,
    tests_summary_path: Path | None,
    command: list[str],
    cards_static_png: bool = True,
    cards_jpg: bool = False,
    cards_backs: bool = True,
    tile_cache_dir: Path | None = None,
) -> dict[str, Any]:
    prepared, diagnostics = validate_input(
        input_path,
        config,
        offline=offline,
        # The generation workers load the walking model independently. Keeping
        # it resident in the orchestrator made the second deterministic child
        # vulnerable to process/memory deadlocks after the first run.
        include_walking=False,
    )
    pre_assessments = assess_coordinates(prepared, config)
    protected_rows_set = {
        item.row
        for item in pre_assessments
        if item.status in {CoordinateStatus.SUSPICIOUS, CoordinateStatus.INVALID, CoordinateStatus.MISSING}
    }
    baseline_quality = json.loads(
        config.resolve_path("baseline_refinement_report").read_text(encoding="utf-8")
    ).get("quality_assessment", {})
    for item in baseline_quality.get("items", []):
        if item.get("status") == "data_quality_blocked":
            protected_rows_set.update(int(row) for row in item.get("row_ids", []))
    protected_rows = sorted(protected_rows_set)
    if mode is OperationMode.STRICT and protected_rows:
        raise DataQualityError(
            f"Modalità strict: {len(protected_rows)} coordinate dubbie richiedono revisione prima della generazione"
        )

    with atomic_directory(run_dir) as temporary:
        protected_path = temporary / "protected_rows.json"
        protected_path.write_bytes(canonical_json_bytes({"rows": protected_rows}))
        run_a = temporary / "candidate_a"
        generation_kwargs = {
            "input_path": input_path,
            "config": config,
            "mode": mode,
            "protected_rows_path": protected_path,
            "offline": offline,
        }
        determinism: dict[str, Any] = {"verified": False, "reason": "secondo run non richiesto"}
        if verify_determinism:
            # Avvia i due processi indipendenti contemporaneamente. In alcuni
            # runtime GIS/BLAS il secondo avvio sequenziale, dopo il teardown
            # del primo, può restare bloccato su inizializzazione nativa.
            # Le directory sono isolate e il confronto resta byte-per-byte.
            run_b = temporary / "candidate_b"
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="territori-determinism") as pool:
                future_a = pool.submit(_single_generation, root=run_a, **generation_kwargs)
                future_b = pool.submit(_single_generation, root=run_b, **generation_kwargs)
                outputs_a = future_a.result()
                outputs_b = future_b.result()
            determinism = {
                "verified": (
                    outputs_a["excel"].read_bytes() == outputs_b["excel"].read_bytes()
                    and outputs_a["map"].read_bytes() == outputs_b["map"].read_bytes()
                ),
                "excel_a_sha256": sha256_file(outputs_a["excel"]),
                "excel_b_sha256": sha256_file(outputs_b["excel"]),
                "html_a_sha256": sha256_file(outputs_a["map"]),
                "html_b_sha256": sha256_file(outputs_b["map"]),
            }
        else:
            outputs_a = _single_generation(root=run_a, **generation_kwargs)

        final_files: dict[str, Path] = {}
        for name, source in outputs_a.items():
            destination = temporary / source.name
            shutil.copy2(source, destination)
            final_files[name] = destination
        # I candidati sono aree di lavoro transitorie: non devono duplicare
        # input reali, cache e artefatti nel run pubblicabile.
        shutil.rmtree(run_a, ignore_errors=True)
        if verify_determinism:
            shutil.rmtree(run_b, ignore_errors=True)

        report = json.loads(final_files["report"].read_text(encoding="utf-8"))
        from generatore_territori.input import load_legacy_territory_output

        output = load_legacy_territory_output(prepared.data, final_files["excel"])
        assessments = assess_coordinates(prepared, config, output.assignment)
        coordinate_summary = coordinate_quality_summary(assessments)
        review, raw_review, autonomy = _review_and_autonomy(report, assessments, prepared)
        _write_review_files(temporary, review, raw_review)
        (temporary / "coordinate_review.json").write_bytes(
            canonical_json_bytes({"summary": coordinate_summary, "items": [item.to_dict() for item in assessments]})
        )

        xlsx_ok, xlsx_errors = _xlsx_basic_valid(final_files["excel"])
        try:
            read_map_payload(final_files["map"])
            map_ok = True
            map_error = ""
        except Exception as error:
            map_ok = False
            map_error = str(error)
        tests = _load_tests_summary(tests_summary_path)
        decision = evaluate_publication(
            report,
            config,
            coordinate_summary=coordinate_summary,
            determinism=determinism,
            tests=tests,
            outputs_valid=xlsx_ok and map_ok,
            manual_cases=autonomy["review_cases"],
        )
        if mode is OperationMode.EXPLORATORY and decision.publishable:
            decision.status = RunStatus.OPERATIONAL
            decision.publishable = False
            decision.reasons.append("La modalità exploratory non pubblica automaticamente")

        report["artifacts"] = {
            "excel": {"path": final_files["excel"].name, "sha256": sha256_file(final_files["excel"])},
            "map": {"path": final_files["map"].name, "sha256": sha256_file(final_files["map"])},
        }
        report["v16"] = {
            "mode": mode.value,
            "seed": int(config.payload["engine"]["seed"]),
            "offline": offline,
            "input_diagnostics": [item.to_dict() for item in diagnostics],
            "coordinate_quality": coordinate_summary,
            "autonomy": autonomy,
            "publication": decision.to_dict(),
            "determinism": determinism,
            "tests": tests,
            "objective": objective_definition(),
            "border_diagnostics": summarize_border_anomalies(
                report.get("final_topology", {}).get("anomalies", [])
            ),
            "output_validation": {
                "xlsx_valid": xlsx_ok,
                "xlsx_errors": xlsx_errors,
                "map_valid": map_ok,
                "map_error": map_error,
            },
        }
        final_files["report"].write_bytes(canonical_json_bytes(report))
        geojson_manifest = export_geojson_bundle(
            final_files["map"], report, config, temporary / "geojson"
        )
        territory_cards_manifest = None
        if cards_static_png:
            resolved_tile_cache = (tile_cache_dir or (temporary / ".tile_cache_osm")).resolve()
            map_payload = read_map_payload(final_files["map"])
            territory_cards_manifest = export_static_osm_card_bundle(
                map_payload,
                temporary / "territory_cards_static_png",
                tile_cache_dir=resolved_tile_cache,
                render_jpg=cards_jpg,
                render_backs=cards_backs,
                workbook_path=final_files["excel"],
                congregation_name=str(config.payload["municipality"].get("name", "")),
            )
            report["artifacts"]["territory_cards_static_png"] = territory_cards_manifest
            final_files["report"].write_bytes(canonical_json_bytes(report))
        baseline_report = json.loads(config.resolve_path("baseline_refinement_report").read_text(encoding="utf-8"))
        comparison = compare_reports(baseline_report, report)
        (temporary / "comparison_v15_v16.json").write_bytes(canonical_json_bytes(comparison))
        write_markdown_report(
            temporary / "REPORT_V16.md",
            render_markdown_report(
                report,
                decision.to_dict(),
                coordinate_summary,
                autonomy,
                comparison,
            ),
        )
        card_outputs = []
        if territory_cards_manifest is not None:
            card_outputs.append(temporary / "territory_cards_static_png" / "manifest.json")
            for item in territory_cards_manifest.get("items", []):
                for key in ("front_png", "back_png", "front_jpg", "back_jpg"):
                    if item.get(key):
                        card_outputs.append(temporary / "territory_cards_static_png" / item[key])
        output_paths = [
            final_files["excel"],
            final_files["map"],
            final_files["report"],
            temporary / "REPORT_V16.md",
            temporary / "review_queue.json",
            temporary / "review_queue.csv",
            temporary / "coordinate_review.json",
            temporary / "comparison_v15_v16.json",
            *(temporary / item["path"] for item in geojson_manifest.values()),
            *card_outputs,
        ]
        manifest = build_manifest(
            project_root=project_root(),
            command=command,
            mode=mode.value,
            seed=int(config.payload["engine"]["seed"]),
            inputs=[
                input_path,
                config.path,
                config.resolve_path("graph"),
                config.resolve_path("geocoding_cache"),
                config.resolve_path("walking_cache"),
                config.resolve_path("baseline_territories"),
                config.resolve_path("comparison_territories"),
                config.resolve_path("quality_baseline_report"),
                config.resolve_path("residual_decisions"),
                config.resolve_path("baseline_refinement_report"),
            ],
            outputs=output_paths,
            config_hash=config.fingerprint(),
            status=decision.status.value,
            determinism=determinism,
            output_root=temporary,
        )
        write_manifest(temporary / "run_manifest.json", manifest)
        return {
            "status": decision.status.value,
            "publishable": decision.publishable,
            "run_dir": str(run_dir.resolve()),
            "report": report,
            "manifest": manifest,
            "comparison": comparison,
        }
